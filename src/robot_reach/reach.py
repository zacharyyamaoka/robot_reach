"""Cartesian reach map: every IK solution at every (position, orientation), with a code each.

Kept from bam_reach v1 (the July 2026 FRs) — these are the semantics, re-implemented batched:

- A solution counts only if IK says OK, it is inside the joint limits, FK of it lands back on the
  target (the round trip, "FR - Reach analysis preserves IK FK collision and consistency truth"),
  and neither your FK/IK nor the optional collision adapter reports a collision for it. Collision is
  your FK/IK's to report (`codes`); unchecked collision is unknown, never "free".
- Four workspace kinds are masks over ONE map ("FR - One dexterous reach map derives workspace
  masks"): reachable, 4-DOF, hemisphere, dexterous.
- Position-only arms get position-only targets ("FR - Lower DoF solvers share the reach-map
  contract"), never a false 6-DOF promise.

New in v2 (Zach, 2026-11-19: "You also need to support like having multiple solutions"): the map
keeps every IK solution (P, O, S), so the viewer can click through them, and it runs vectorised.
The S axis is the solver's output slot; array names keep "branch" (`n_branches`), user-facing text
says "IK solution". When the arm names its IK configurations (`Arm.configurations`), every working
solution is tagged from its posture (`sol_config`), never from its slot.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import schema as _schema
from .arm import CHUNK, Arm
from .codes import Code, code_table, remap
from .configurations import IKConfigurations
from .orientations import SUBSETS, OrientationSet

VERSION = 3
SCHEMA = _schema.name("reach_map", VERSION)
# v2 (2026-11-23): `sol_config` (the IK configuration of every working solution) and its questions in
# meta["configurations"]. v1 still loads, without configurations.
# v3 (2026-12-06, the core contract): the orientation set's three masks (`subset_*`) are always saved, as computed once
# on the set, and meta["codes"] records the {name: int} code table (robot_msgs IKFailure names are aliases), so a later
# reader can remap the ints. v1/v2 load through `_upgrade_reach_map`: masks re-derived from tilt, today's code table.
READABLE = tuple(_schema.name("reach_map", v) for v in range(1, VERSION + 1))


def _wrap_into_limits(q: np.ndarray, lower: np.ndarray, upper: np.ndarray, revolute: np.ndarray) -> np.ndarray:
    """Shift revolute joints by +-2pi when that lands them inside their limits."""
    q = q.copy()
    for shift in (2 * np.pi, -2 * np.pi):
        out = (q < lower) | (q > upper)
        moved = q + shift
        fix = out & revolute & (moved >= lower) & (moved <= upper)
        q[fix] = moved[fix]
    return q


def _rotation_error(Ra: np.ndarray, Rb: np.ndarray, task: str) -> np.ndarray:
    if task == "pose":
        cos = (np.trace(np.swapaxes(Ra, -1, -2) @ Rb, axis1=-2, axis2=-1) - 1) / 2
    elif task == "axis":
        cos = np.sum(Ra[..., :, 2] * Rb[..., :, 2], axis=-1)
    else:
        return np.zeros(Ra.shape[:-2])
    return np.arccos(np.clip(cos, -1.0, 1.0))


@dataclass(frozen=True, eq=False)
class ReachMap:
    arm_name: str
    joint_names: tuple[str, ...]
    task: str
    positions: np.ndarray  # (P, 3) in the arm base frame
    orientations: OrientationSet  # O orientations shared by every position
    code: np.ndarray  # (P, O, S) int8 final code per IK branch
    sol_index: np.ndarray  # (K,) flat index into (P, O, S) of every OK branch
    sol_q: np.ndarray  # (K, dof) float32 joints of every OK branch
    seconds: float = 0.0
    meta: dict = field(default_factory=dict)
    sol_config: np.ndarray | None = None  # (K,) uint8 IK configuration of every OK solution, or None
    configurations: IKConfigurations | None = None  # the questions behind sol_config (tag function optional)

    # ------------------------------------------------------------------ shapes
    @property
    def n_positions(self) -> int:
        return self.code.shape[0]

    @property
    def n_orientations(self) -> int:
        return self.code.shape[1]

    @property
    def n_branches(self) -> int:
        return self.code.shape[2]

    # ------------------------------------------------------------------ projections
    @property
    def n_solutions(self) -> np.ndarray:
        """(P, O) count of distinct OK IK branches."""
        return np.sum(self.code == Code.OK, axis=2)

    @property
    def valid_mask(self) -> np.ndarray:
        """(P, O) at least one OK branch. Same field as bam_reach v1."""
        return self.n_solutions > 0

    @property
    def reach_scores(self) -> np.ndarray:
        """(P,) fraction of the orientation set reachable. Same field as bam_reach v1."""
        return self.valid_mask.mean(axis=1)

    @property
    def joint_solutions(self) -> np.ndarray:
        """(P, O, dof) the first OK branch per pose, NaN where none. bam_reach v1's shape, which
        robot_trajectories duck-types; use `solutions()` for every branch."""
        out = np.full((self.n_positions * self.n_orientations, len(self.joint_names)), np.nan)
        pose_of = self.sol_index // self.n_branches
        first = np.unique(pose_of, return_index=True)[1]
        out[pose_of[first]] = self.sol_q[first]
        return out.reshape(self.n_positions, self.n_orientations, -1)

    def score(self, kind: str = "dexterous") -> np.ndarray:
        """(P,) fraction of the kind's orientation subset that has an OK branch; NaN when the set holds no
        orientation of that kind (not tested)."""
        if self.task == "position" or kind == "reachable":
            return self.valid_mask.any(axis=1).astype(float)
        mask = self.orientations.subset(kind)
        if not mask.any():
            return np.full(self.n_positions, np.nan)
        return self.valid_mask[:, mask].mean(axis=1)

    def workspace(self, kind: str = "reachable", threshold: float = 1.0) -> np.ndarray:
        """(P,) bool: points that belong to the kind. Thresholds default to 1.0 (all orientations
        of the subset), as in v1; lower it to forgive sampling at the boundary. A kind the orientation
        set never tested (an empty subset) is False everywhere: not claimed."""
        if kind == "reachable":
            return self.valid_mask.any(axis=1)
        if self.task == "position" or not self.orientations.tested(kind):
            return np.zeros(self.n_positions, bool)  # explicit: not claimed, not computed
        return self.score(kind) >= threshold - 1e-9

    def untested_levels(self) -> tuple[int, ...]:
        """The `codes.LEVEL_NAMES` keys this map cannot judge: from the first level whose orientation subset is
        empty, on (levels are nested, so nothing above an untested level is claimed either). () for the
        default tilt-ring set; (4, 5, 6) for a Fibonacci set with no orientation exactly along the approach."""
        if self.task == "position":
            return ()
        for key, kind in ((4, "top_down"), (5, "hemisphere"), (6, "dexterous")):
            if not self.orientations.tested(kind):
                return tuple(k for k in (4, 5, 6) if k >= key)
        return ()

    def levels(self, threshold: float = 1.0) -> np.ndarray:
        """(P,) the workspace level of each point, as an int key of `codes.LEVEL_NAMES`: 0 unreachable,
        3 reachable, 4 top-down, 5 hemisphere, 6 dexterous (the highest that holds; nested).

        A level whose orientation subset is empty is NOT TESTED (`untested_levels()`): the ladder stops below
        it and never promotes a point past it. WHY (spike, docs/proposals/api-layout-2026-12-06.md): with
        graspnet's Fibonacci views, which hold no exact "down", nesting called 115 of 117 belt points top-down
        while zero top-down orientations had been tested."""
        lv = np.where(self.workspace("reachable"), 3, 0)
        if self.task != "position":
            for key, kind in ((4, "four_dof"), (5, "hemisphere"), (6, "dexterous")):
                if not self.orientations.tested(kind):
                    break  # not tested: the ladder stops here
                lv = np.where(self.workspace(kind, threshold), key, lv)
        return lv

    def solutions(self, p: int) -> list[tuple[int, int, np.ndarray]]:
        """Every OK solution at position p: [(orientation index, solver slot, q), ...]."""
        lo = p * self.n_orientations * self.n_branches
        hi = lo + self.n_orientations * self.n_branches
        a, b = np.searchsorted(self.sol_index, [lo, hi])
        out = []
        for flat, q in zip(self.sol_index[a:b], self.sol_q[a:b]):
            rest = flat - lo
            out.append((int(rest // self.n_branches), int(rest % self.n_branches), q.astype(float)))
        return out

    def solution_configs(self, p: int) -> np.ndarray | None:
        """(n,) IK configuration index of each `solutions(p)` entry, same order; None without them."""
        if self.sol_config is None:
            return None
        lo = p * self.n_orientations * self.n_branches
        a, b = np.searchsorted(self.sol_index, [lo, lo + self.n_orientations * self.n_branches])
        return self.sol_config[a:b]

    def filtered(self, allowed: np.ndarray) -> ReachMap:
        """The map with only the IK configurations in `allowed` ((n_configurations,) bool): every other
        working solution becomes ``Code.EXCLUDED``, so counts, levels and scores follow the filter.
        Needs `sol_config`; all allowed returns self."""
        allowed = np.asarray(allowed, bool)
        if self.sol_config is None or allowed.all():
            return self
        drop = ~allowed[self.sol_config]
        code = self.code.copy()
        code.reshape(-1)[self.sol_index[drop]] = Code.EXCLUDED
        keep = ~drop
        return ReachMap(self.arm_name, self.joint_names, self.task, self.positions, self.orientations, code,
                        self.sol_index[keep], self.sol_q[keep], self.seconds, dict(self.meta),
                        self.sol_config[keep], self.configurations)

    def code_counts(self) -> dict[str, int]:
        """How many branches ended on each code (PAD excluded)."""
        vals, counts = np.unique(self.code[self.code != Code.PAD], return_counts=True)
        return {Code(int(v)).name: int(c) for v, c in zip(vals, counts)}

    def target(self, p: int, o: int) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.orientations.R[o]
        T[:3, 3] = self.positions[p]
        return T

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> Path:
        """Versioned, compressed, pickle-free (kept from v1)."""
        path = Path(path)
        if not path.name.endswith(".reach.npz"):
            path = path.with_name(path.name + ".reach.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema": SCHEMA,
            "arm_name": self.arm_name,
            "joint_names": list(self.joint_names),
            "task": self.task,
            "seconds": self.seconds,
            "meta": self.meta,
            "configurations": None if self.configurations is None else self.configurations.to_json(),
            "codes": code_table(),
        }
        extra = {} if self.sol_config is None else {"sol_config": self.sol_config}
        # the set's masks, always (v3): a v2 reader ignores them and re-derives from tilt
        extra.update({f"subset_{name}": np.asarray(mask, bool) for name, mask in self.orientations.masks.items()})
        np.savez_compressed(
            path,
            **extra,
            meta=np.frombuffer(json.dumps(meta).encode(), np.uint8),
            positions=self.positions,
            R=self.orientations.R,
            tilt=self.orientations.tilt,
            roll=self.orientations.roll,
            approach=self.orientations.approach,
            code=self.code,
            sol_index=self.sol_index,
            sol_q=self.sol_q,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> ReachMap:
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode())
            version = _schema.version_of(meta.get("schema"), "reach_map", current=VERSION, where=str(path))
            arrays = _upgrade_reach_map({k: z[k] for k in z.files}, meta, version)
            configs = meta.get("configurations")
            subsets = {name: arrays[f"subset_{name}"] for name in SUBSETS if f"subset_{name}" in arrays} or None
            z = arrays
            return cls(
                arm_name=meta["arm_name"],
                joint_names=tuple(meta["joint_names"]),
                task=meta["task"],
                positions=z["positions"],
                orientations=OrientationSet(R=z["R"], tilt=z["tilt"], roll=z["roll"], approach=z["approach"], subsets=subsets),
                code=z["code"],
                sol_index=z["sol_index"],
                sol_q=z["sol_q"],
                seconds=float(meta.get("seconds", 0.0)),
                meta=meta.get("meta", {}),
                sol_config=z["sol_config"] if "sol_config" in z else None,
                configurations=None if not configs else IKConfigurations.from_json(configs),
            )


def checked_inverse(
    arm: Arm,
    T: np.ndarray,
    *,
    pos_tol: float = 1e-4,
    rot_tol: float = 1e-3,
    dedupe_tol: float = 1e-5,
    floor_z: float | None = None,
    torque: bool = True,
    singular_tol: float = 0.0,
    w_ref: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Every IK solution of every target, each re-checked: (q (N, S, dof), code (N, S)); `Code.OK` only where it holds.

    The engine's one check, the same for the reach map and for every other caller that asks IK (ready poses,
    pose goals): 1. joint limits (after trying the +-2pi twin of each revolute joint, which moves q into range),
    2. the FK round trip (`pos_tol` m, `rot_tol` rad, as far as `arm.task` asks), 3. duplicates (a later slot with
    the same joints becomes PAD), 4. what your FK says about the posture, then the collision adapter / `floor_z`,
    5. gravity torque against `arm.torque_limits` (`torque=False` skips it), 6. singularity (`singular_tol` > 0).

    WHY one function (2026-12-06, docs/proposals/api-layout-2026-12-06.md): ready.py and goals.py called
    `arm.inverse` directly and never re-ran the round trip, so a solver that said OK at the wrong pose was
    believed there. "Never trust a solver's OK" holds only if every IK call goes through here."""
    T = np.asarray(T, float).reshape(-1, 4, 4)
    lower, upper = np.asarray(arm.lower, float), np.asarray(arm.upper, float)
    revolute = np.asarray(arm.meta.get("revolute", [True] * arm.dof), bool)
    torque_lim = None if (arm.torque_limits is None or not torque) else np.asarray(arm.torque_limits, float)
    q, code = arm.inverse(T)
    q = np.array(q, float)
    n, S, dof = q.shape
    code = np.array(code, np.int8)
    live = code == Code.OK
    # 1. joint limits (after trying the +-2pi twin of each revolute joint)
    if live.any():
        qq = _wrap_into_limits(q[live], lower, upper, revolute)
        q[live] = qq
        inside = np.all((qq >= lower - 1e-9) & (qq <= upper + 1e-9), axis=1)
        sub = code[live]
        sub[~inside] = Code.JOINT_LIMIT
        code[live] = sub
    # 2. FK round trip
    live = code == Code.OK
    fk_said = np.full(code.shape, int(Code.OK), np.int8)  # what your FK says about each posture
    if live.any():
        T_fk, fk_code = arm.forward_codes(q[live])
        fk_said[live] = fk_code
        tgt = np.repeat(T[:, None], S, axis=1)[live]
        perr = np.linalg.norm(T_fk[:, :3, 3] - tgt[:, :3, 3], axis=1)
        rerr = _rotation_error(T_fk[:, :3, :3], tgt[:, :3, :3], arm.task)
        bad = fk_code == Code.FK_FAIL
        sub = code[live]
        sub[bad] = Code.FK_FAIL
        sub[~bad & ((perr > pos_tol) | (rerr > rot_tol))] = Code.FK_MISMATCH
        code[live] = sub
    # 3. duplicates: two branches that are the same joint vector count once
    if S > 1:
        for a in range(S):
            for b in range(a + 1, S):
                both = (code[:, a] == Code.OK) & (code[:, b] == Code.OK)
                if both.any():
                    same = both & (np.max(np.abs(q[:, a] - q[:, b]), axis=1) < dedupe_tol)
                    code[same, b] = Code.PAD
    # 4. what your FK said about the posture (a self-collision), then the optional collision
    #    adapter / floor, 5. torque, 6. singularity — only on survivors
    flagged = (code == Code.OK) & (fk_said != Code.OK)
    code[flagged] = fk_said[flagged]
    live = code == Code.OK
    if live.any():
        hit = arm.collision_codes(q[live], floor_z=floor_z)
        if hit is not None:
            sub = code[live]
            sub[hit != Code.OK] = hit[hit != Code.OK]
            code[live] = sub
    live = code == Code.OK
    if live.any() and torque_lim is not None:
        tau = arm.gravity_torque(q[live])
        if tau is not None:
            sub = code[live]
            sub[np.any(np.abs(tau) > torque_lim, axis=1)] = Code.TORQUE_LIMIT
            code[live] = sub
    live = code == Code.OK
    if live.any():
        sing = arm.is_singular(q[live], singular_tol=singular_tol, w_ref=w_ref)
        if sing is not None:
            sub = code[live]
            sub[sing] = Code.SINGULAR
            code[live] = sub
    return q, code


def reach_map(
    arm: Arm,
    positions: np.ndarray,
    orientations: OrientationSet | None = None,
    *,
    pos_tol: float = 1e-4,
    rot_tol: float = 1e-3,
    dedupe_tol: float = 1e-5,
    floor_z: float | None = None,
    singular_tol: float = 0.0,
    w_ref: float | None = None,
    progress=None,
) -> ReachMap:
    """IK every branch at every (position, orientation); classify each branch (`checked_inverse`).

    `pos_tol` / `rot_tol` are the FK round-trip tolerances (m, rad). `singular_tol` (relative to
    `w_ref`, a typical manipulability) marks near-singular branches SINGULAR; 0 turns it off."""
    t0 = time.perf_counter()
    positions = np.asarray(positions, float).reshape(-1, 3)
    if orientations is None or arm.task == "position":
        orientations = OrientationSet.identity()
    P, O = len(positions), len(orientations)

    codes_chunks, idx_chunks, q_chunks = [], [], []
    width = None
    n_targets = P * O
    for start in range(0, n_targets, CHUNK):
        flat = np.arange(start, min(start + CHUNK, n_targets))
        p_idx, o_idx = flat // O, flat % O
        T = np.zeros((len(flat), 4, 4))
        T[:, :3, :3] = orientations.R[o_idx]
        T[:, :3, 3] = positions[p_idx]
        T[:, 3, 3] = 1.0
        q, code = checked_inverse(arm, T, pos_tol=pos_tol, rot_tol=rot_tol, dedupe_tol=dedupe_tol, floor_z=floor_z,
                                  singular_tol=singular_tol, w_ref=w_ref)
        n, S, dof = q.shape

        width = S if width is None else max(width, S)
        rows, cols = np.nonzero(code == Code.OK)
        idx_chunks.append(((flat[rows]) * S, cols, S))
        q_chunks.append(q[rows, cols].astype(np.float32))
        codes_chunks.append(code)
        if progress is not None:
            progress(min(start + CHUNK, n_targets), n_targets)

    S = width or 1
    code_all = np.full((n_targets, S), int(Code.PAD), np.int8)
    row = 0
    sol_index, sol_q = [], []
    for code, (base, cols, s), q in zip(codes_chunks, idx_chunks, q_chunks):
        n = len(code)
        code_all[row : row + n, : code.shape[1]] = code
        # re-index flat (target * s + branch) into the global width S
        sol_index.append((base // s) * S + cols)
        sol_q.append(q)
        row += n
    sol_index = np.concatenate(sol_index) if sol_index else np.zeros(0, np.int64)
    sol_q = np.concatenate(sol_q) if sol_q else np.zeros((0, arm.dof), np.float32)
    order = np.argsort(sol_index, kind="stable")
    configs = getattr(arm, "configurations", None)
    sol_config = None
    if configs is not None and configs.tag is not None:
        sol_config = configs.configuration(sol_q[order].astype(float)) if len(sol_q) else np.zeros(0, np.uint8)
    return ReachMap(
        arm_name=arm.name,
        joint_names=arm.joint_names,
        task=arm.task,
        positions=positions,
        orientations=orientations,
        code=code_all.reshape(P, O, S),
        sol_index=sol_index[order].astype(np.int64),
        sol_q=sol_q[order],
        seconds=time.perf_counter() - t0,
        meta={"pos_tol": pos_tol, "rot_tol": rot_tol, "floor_z": floor_z, "singular_tol": singular_tol},
        sol_config=sol_config,
        configurations=configs,
    )


def _upgrade_reach_map(arrays: dict, meta: dict, version: int) -> dict:
    """A reach map file's arrays as today's layout (the explicit upgrade path, oldest first):

    - v1 -> v2: no `sol_config` (the loader tags it from the arm, when the arm can, `analyze.load`);
    - v2 -> v3: no `subset_*` masks unless the set had its own (the OrientationSet re-derives the default ones from
      tilt, exactly what v2 did on every read), no code table (today's ints, unchanged since v1);
    - v3: codes remapped through the saved table if a later release ever renumbers them (`codes.remap`)."""
    out = dict(arrays)
    out["code"] = remap(out["code"], meta.get("codes") if version >= 3 else None)
    return out
