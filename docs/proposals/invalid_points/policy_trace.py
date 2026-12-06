"""The policy trace: what `reach_map` decides about every IK answer, kept rule by rule instead of first-fail-wins.

    from policy_trace import PolicyTrace
    trace = PolicyTrace.compute(result)          # re-solves IK at the map's targets; every rule on every answer
    trace.save(folder / "policy.trace.npz")      # pickle-free; schema string inside
    trace.replay(result.reach.code) == result.reach.code   # the library's own final codes, rebuilt (checked)

WHY it exists (measured 2026-12-06): a saved ReachMap keeps ONE final code per (point, orientation, IK slot)
(`reach.py:69`) and the joints of the OK answers only (`reach.py:70-71`, filled at `reach.py:339-341`). The rejected
joints are dropped, the checks short-circuit (`reach.py:282-336`: a branch outside its limits is never FK'd, collided
or torque-checked) and no margin is kept. So "the solver found q, the policy rejected it, by which rule, by how much"
cannot be read from a saved result today. This module is the smallest thing that can: it repeats `reach_map`'s
checks on the solver's raw answers, all of them on every answer, and keeps a margin per rule.

NOT a src/ change: a prototype for the proposals. It imports only robot_reach's public pieces plus the private
`_wrap_into_limits` / `_rotation_error` helpers it must agree with.

Rules, in the library's order (bit in `failed`):

| bit | rule        | margin kept (positive = passes)                    | code it becomes   |
|-----|-------------|----------------------------------------------------|-------------------|
| 1   | joint_limit | rad to the nearest limit, worst joint (+-2pi twin)  | JOINT_LIMIT       |
| 2   | round_trip  | FK(IK) position / rotation error vs tolerance      | FK_FAIL / FK_MISMATCH |
| 4   | duplicate   | -                                                  | PAD (not a failure) |
| 8   | posture     | the code your FK returned for the posture          | that code         |
| 16  | collision   | the adapter's code; clearance (m) when it gives one | its code          |
| 32  | torque      | 1 - max |tau| / limit, worst joint                   | TORQUE_LIMIT      |
| 64  | singular    | manipulability / (tol * w_ref) - 1                  | SINGULAR          |
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_reach.arm import CHUNK
from robot_reach.codes import Code
from robot_reach.reach import _rotation_error, _wrap_into_limits

SCHEMA = "robot_reach.policy_trace.v0"
RULES = ("joint_limit", "round_trip", "duplicate", "posture", "collision", "torque", "singular")
BIT = {name: 1 << i for i, name in enumerate(RULES)}
NOT = {name: np.uint8(0xFF ^ bit) for name, bit in BIT.items()}  # numpy 2: ~int is negative and will not fit a uint8
RULE_LABELS = {"joint_limit": "joint limit", "round_trip": "FK(IK) round trip", "duplicate": "duplicate",
               "posture": "FK's own code", "collision": "collision / floor", "torque": "torque", "singular": "singular"}
RULE_CODES = {"joint_limit": Code.JOINT_LIMIT, "round_trip": Code.FK_MISMATCH, "posture": Code.SELF_COLLISION,
              "collision": Code.ENVIRONMENT_COLLISION, "torque": Code.TORQUE_LIMIT, "singular": Code.SINGULAR}
ANSWERED_NOT_OK = "solver"  # the solver answered with its own failure code (it had a q, it rejected it itself)


@dataclass(eq=False)
class PolicyTrace:
    """One row per IK answer the solver returned with q (code OK from the solver, or its own rejection)."""

    shape: tuple[int, int, int]  # (P, O, S) of the map
    flat: np.ndarray  # (A,) int64 index into (P, O, S)
    q: np.ndarray  # (A, dof) float32 joints after the +-2pi twin (what the library judged)
    solver_code: np.ndarray  # (A,) int8: OK, or the solver's own rejection (JOINT_LIMIT, SELF_COLLISION, ...)
    failed: np.ndarray  # (A,) uint8 bitmask over RULES, every rule evaluated (no short circuit)
    limit_margin: np.ndarray  # (A,) float32 rad, worst joint; negative = outside
    limit_joint: np.ndarray  # (A,) int8 the worst joint
    pos_err: np.ndarray  # (A,) float32 m
    rot_err: np.ndarray  # (A,) float32 rad
    fk_code: np.ndarray  # (A,) int8 what FK said about the posture
    collision_code: np.ndarray  # (A,) int8 adapter + floor (OK when free; PAD when nothing checked)
    clearance: np.ndarray  # (A,) float32 m: the tightest clearance the adapter/floor reported (NaN = not given)
    torque_ratio: np.ndarray  # (A,) float32 max |tau| / limit (NaN = no torque model)
    torque_joint: np.ndarray  # (A,) int8
    manip_ratio: np.ndarray  # (A,) float32 w / (singular_tol * w_ref) (NaN = no generic test)
    own_singular: np.ndarray  # (A,) bool the mechanism's own singular() said so
    meta: dict

    # ------------------------------------------------------------------ build
    @classmethod
    def compute(cls, result, clearance_fn=None, progress=None) -> PolicyTrace:
        """Re-solve IK at every target of `result.reach` and evaluate every rule on every answer.

        `clearance_fn(arm, q) -> (N,) m` optionally gives the collision adapter's signed clearance."""
        arm, m, cfg = result.arm, result.reach, result.config
        floor_z, singular_tol, w_ref = cfg.get("floor_z"), float(cfg.get("singular_tol") or 0.0), cfg.get("w_ref")
        pos_tol, rot_tol = float(m.meta.get("pos_tol", 1e-4)), float(m.meta.get("rot_tol", 1e-3))
        lower, upper = np.asarray(arm.lower, float), np.asarray(arm.upper, float)
        revolute = np.asarray(arm.meta.get("revolute", [True] * arm.dof), bool)
        torque_lim = None if arm.torque_limits is None else np.asarray(arm.torque_limits, float)
        P, O, S = m.code.shape
        cols = {k: [] for k in ("flat", "q", "solver_code", "failed", "limit_margin", "limit_joint", "pos_err", "rot_err", "fk_code",
                                "collision_code", "clearance", "torque_ratio", "torque_joint", "manip_ratio", "own_singular")}
        n_targets = P * O
        for start in range(0, n_targets, CHUNK):
            flat_t = np.arange(start, min(start + CHUNK, n_targets))
            T = np.zeros((len(flat_t), 4, 4))
            T[:, :3, :3] = m.orientations.R[flat_t % O]
            T[:, :3, 3] = m.positions[flat_t // O]
            T[:, 3, 3] = 1.0
            q, scode = arm.inverse(T)
            s = q.shape[1]
            has_q = (scode != Code.PAD) & (scode != Code.NO_SOLUTION)
            rows, slots = np.nonzero(has_q)
            if not len(rows):
                continue
            qq = _wrap_into_limits(q[rows, slots], lower, upper, revolute)
            sc = scode[rows, slots].astype(np.int8)
            failed = np.zeros(len(rows), np.uint8)
            # 1. joint limits: signed margin per joint, the worst one kept
            per_joint = np.minimum(qq - lower, upper - qq)
            lj = np.argmin(per_joint, axis=1)
            lm = per_joint[np.arange(len(rows)), lj]
            failed[lm < -1e-9] |= BIT["joint_limit"]
            # 2. FK round trip (evaluated even outside the limits: the trace never short-circuits)
            T_fk, fk_code = arm.forward_codes(qq)
            tgt = T[rows]
            with np.errstate(invalid="ignore"):
                perr = np.linalg.norm(T_fk[:, :3, 3] - tgt[:, :3, 3], axis=1)
                rerr = _rotation_error(T_fk[:, :3, :3], tgt[:, :3, :3], arm.task)
            bad_fk = (fk_code == Code.FK_FAIL) | ~(perr <= pos_tol) | ~(rerr <= rot_tol)
            failed[bad_fk] |= BIT["round_trip"]
            # 3. duplicates, as the library judges them: among answers that passed 1 and 2, a later slot equal to an earlier
            alive = sc == Code.OK
            alive &= (failed & (BIT["joint_limit"] | BIT["round_trip"])) == 0
            qfull = np.full((len(flat_t), s, arm.dof), np.nan)
            qfull[rows[alive], slots[alive]] = qq[alive]
            for a in range(s):
                for b in range(a + 1, s):
                    same = np.max(np.abs(qfull[:, a] - qfull[:, b]), axis=1) < 1e-5
                    hit = same[rows] & (slots == b) & alive
                    failed[hit] |= BIT["duplicate"]
            # 4. the posture code your FK returned
            failed[(fk_code != Code.OK) & (fk_code != Code.FK_FAIL)] |= BIT["posture"]
            # 5. collision adapter + floor, on every answer
            cc = arm.collision_codes(qq, floor_z=floor_z)
            cc = np.full(len(rows), int(Code.PAD), np.int8) if cc is None else cc.astype(np.int8)
            failed[(cc != Code.OK) & (cc != Code.PAD)] |= BIT["collision"]
            clear = np.full(len(rows), np.nan, np.float32)
            if clearance_fn is not None:
                clear = np.asarray(clearance_fn(arm, qq), np.float32)
            if floor_z is not None:
                fz = (arm.chain(qq)[:, 1:, 2].min(1) - floor_z).astype(np.float32)
                clear = np.where(np.isnan(clear), fz, np.minimum(clear, fz))
            # 6. torque
            tr = np.full(len(rows), np.nan, np.float32)
            tj = np.zeros(len(rows), np.int8)
            if torque_lim is not None:
                tau = arm.gravity_torque(qq)
                if tau is not None:
                    ratio = np.abs(tau) / torque_lim
                    tj = np.argmax(ratio, axis=1).astype(np.int8)
                    tr = ratio.max(1).astype(np.float32)
                    failed[tr > 1.0] |= BIT["torque"]
            # 7. singular: the mechanism's own test, and manipulability against tol * w_ref
            own = np.zeros(len(rows), bool) if arm.singular is None else np.asarray(arm.singular(qq), bool)
            mr = np.full(len(rows), np.nan, np.float32)
            if singular_tol > 0 and w_ref:
                mr = (arm.manipulability(qq) / (singular_tol * w_ref)).astype(np.float32)
            generic = singular_tol > 0 and bool(w_ref)
            # the library's test (arm.is_singular): own OR NOT (w >= tol * w_ref); a NaN manipulability counts as singular
            failed[own | (generic & ~(mr >= 1.0))] |= BIT["singular"]
            for k, v in (("flat", (flat_t[rows] * S + slots).astype(np.int64)), ("q", qq.astype(np.float32)), ("solver_code", sc),
                         ("failed", failed), ("limit_margin", lm.astype(np.float32)), ("limit_joint", lj.astype(np.int8)),
                         ("pos_err", perr.astype(np.float32)), ("rot_err", rerr.astype(np.float32)), ("fk_code", fk_code.astype(np.int8)),
                         ("collision_code", cc), ("clearance", clear), ("torque_ratio", tr), ("torque_joint", tj),
                         ("manip_ratio", mr), ("own_singular", own)):
                cols[k].append(v)
            if progress is not None:
                progress(min(start + CHUNK, n_targets), n_targets)
        arrays = {k: np.concatenate(v) for k, v in cols.items()}
        meta = {"schema": SCHEMA, "arm": arm.name, "joint_names": list(arm.joint_names), "pos_tol": pos_tol, "rot_tol": rot_tol,
                "floor_z": floor_z, "singular_tol": singular_tol, "w_ref": w_ref, "lower": list(lower), "upper": list(upper),
                "torque_limits": None if torque_lim is None else list(torque_lim)}
        return cls(shape=(P, O, S), meta=meta, **arrays)

    # ------------------------------------------------------------------ the library's verdict, rebuilt
    def final_codes(self, enabled: dict[str, bool] | None = None, **relax) -> np.ndarray:
        """(A,) the final code of every answer, first-fail-wins in the library's order (`reach.py:282-336`).
        `enabled` switches rules off; `relax` = `what_if`'s thresholds."""
        on = {r: True for r in RULES} | (enabled or {})
        fails = self.what_if(**relax)
        final = self.solver_code.copy()
        live = final == Code.OK
        for rule in RULES:
            if not on[rule]:
                continue
            hit = live & ((fails & BIT[rule]) > 0)
            if rule == "round_trip":
                final[hit] = np.where(self.fk_code[hit] == Code.FK_FAIL, int(Code.FK_FAIL), int(Code.FK_MISMATCH))
            elif rule == "posture":
                final[hit] = self.fk_code[hit]
            elif rule == "collision":
                final[hit] = np.where(self.collision_code[hit] == Code.PAD, int(Code.COLLISION), self.collision_code[hit])
            else:
                final[hit] = {"joint_limit": Code.JOINT_LIMIT, "duplicate": Code.PAD, "torque": Code.TORQUE_LIMIT,
                              "singular": Code.SINGULAR}[rule]
            live &= ~hit
        return final

    def replay(self, base: np.ndarray, enabled: dict[str, bool] | None = None, **relax) -> np.ndarray:
        """(P, O, S) codes: `base` (the saved `ReachMap.code`) with every answered slot re-decided from the trace.
        The library never changes a slot the solver did not answer (NO_SOLUTION / PAD), so with defaults this must
        equal `base` exactly: compute.py checks it, the trace's oracle."""
        code = np.array(base, np.int8, copy=True).reshape(-1)
        code[self.flat] = self.final_codes(enabled, **relax)
        return code.reshape(self.shape)

    def what_if(self, limit_slack=0.0, clearance_slack=0.0, singular_scale=1.0, torque_scale=1.0) -> np.ndarray:
        """(A,) the failure bitmask under relaxed thresholds (margins are kept, so no IK or FK is re-run)."""
        f = self.failed.copy()
        if limit_slack:
            f = np.where(self.limit_margin >= -1e-9 - limit_slack, f & NOT["joint_limit"], f | BIT["joint_limit"]).astype(np.uint8)
        if clearance_slack and np.isfinite(self.clearance).any():
            known = np.isfinite(self.clearance)
            free = known & (self.clearance >= -clearance_slack)
            f = np.where(free, f & NOT["collision"], f).astype(np.uint8)
        if singular_scale != 1.0 and np.isfinite(self.manip_ratio).any():
            gen = np.isfinite(self.manip_ratio)
            low = gen & (self.manip_ratio * singular_scale < 1.0) | self.own_singular
            f = np.where(gen, np.where(low, f | BIT["singular"], f & NOT["singular"]), f).astype(np.uint8)
        if torque_scale != 1.0 and np.isfinite(self.torque_ratio).any():
            over = np.isfinite(self.torque_ratio) & (self.torque_ratio > torque_scale)
            f = np.where(np.isfinite(self.torque_ratio), np.where(over, f | BIT["torque"], f & NOT["torque"]), f).astype(np.uint8)
        return f

    # ------------------------------------------------------------------ per point
    def point_of(self) -> np.ndarray:
        P, O, S = self.shape
        return self.flat // (O * S)

    def solver_reached(self) -> np.ndarray:
        """(P,) bool: the solver returned some q at some orientation (before any re-check)."""
        out = np.zeros(self.shape[0], bool)
        out[self.point_of()[self.solver_code == Code.OK]] = True
        return out

    def admitted(self, enabled: dict[str, bool] | None = None, **relax) -> np.ndarray:
        """(P,) bool: some answer passes every enabled rule (== reachable in the library's map with defaults)."""
        out = np.zeros(self.shape[0], bool)
        out[self.point_of()[self.final_codes(enabled, **relax) == Code.OK]] = True
        return out

    def sole_blocker(self, rule: str) -> np.ndarray:
        """(P,) bool: rejected today, admitted if only `rule` were switched off."""
        return ~self.admitted() & self.admitted(enabled={rule: False})

    def blocking_rule(self, enabled: dict[str, bool] | None = None, **relax) -> np.ndarray:
        """(P,) int8 per point the solver reached but the policy rejects: index into RULES of the rule that alone
        admits it when switched off (the first such, in RULES order), -2 = several rules together, -1 = not blocked.
        `enabled` / `relax`: judged under a what-if (a rule already off cannot block)."""
        enabled = dict(enabled or {})
        out = np.full(self.shape[0], -1, np.int8)
        blocked = self.solver_reached() & ~self.admitted(enabled, **relax)
        out[blocked] = -2
        for i, rule in reversed(list(enumerate(RULES))):
            if rule == "duplicate" or enabled.get(rule, True) is False:
                continue
            out[blocked & self.admitted(enabled | {rule: False}, **relax)] = i
        return out

    def rows_at(self, p: int) -> np.ndarray:
        P, O, S = self.shape
        lo, hi = np.searchsorted(self.flat, [p * O * S, (p + 1) * O * S])
        return np.arange(lo, hi)

    # ------------------------------------------------------------------ persistence (pickle-free)
    FIELDS = ("flat", "q", "solver_code", "failed", "limit_margin", "limit_joint", "pos_err", "rot_err", "fk_code", "collision_code",
              "clearance", "torque_ratio", "torque_joint", "manip_ratio", "own_singular")
    # the smallest useful subset: the bitmask + one margin per rule; the q is re-solved on click (deterministic IK)
    SLIM = ("flat", "failed", "limit_margin", "limit_joint", "clearance", "torque_ratio", "manip_ratio")

    def save(self, path, slim: bool = False) -> Path:
        path = Path(path)
        keep = self.SLIM if slim else self.FIELDS
        arrays = {k: getattr(self, k) for k in keep}
        if slim:  # float16 margins: a margin is read by a person, 3 significant digits is plenty
            arrays = {k: (v.astype(np.float16) if v.dtype == np.float32 else v) for k, v in arrays.items()}
            arrays["flat"] = self.flat.astype(np.uint32 if self.flat.max(initial=0) < 2**32 else np.int64)
        meta = dict(self.meta, shape=list(self.shape), slim=slim)
        np.savez_compressed(path, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrays)
        return path

    @classmethod
    def load(cls, path) -> PolicyTrace:
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode())
            if meta.get("schema") != SCHEMA:
                raise ValueError(f"{path}: schema {meta.get('schema')!r}, expected {SCHEMA}")
            if meta.get("slim"):
                raise ValueError(f"{path}: a slim trace (no q); load the full one")
            arrays = {k: z[k] for k in cls.FIELDS}
        return cls(shape=tuple(meta.pop("shape")), meta=meta, **arrays)
