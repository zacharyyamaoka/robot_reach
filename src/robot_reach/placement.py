"""Robot placement: where to put an arm's base so it covers the most of a box-shaped workspace.

    import robot_reach as rr
    from robot_reach.placement import ReachGrid, WorkBox, Param, optimise

    grid = ReachGrid.from_result(rr.load("out/ur5e_urdf"))
    box = WorkBox(size=(0.60, 0.40, 0.20), center=(0.0, 0.0, 0.10))         # width, length, height; world, m
    search = optimise(grid, box, kind="top_down", secondary="highest",
                      params={"x": Param.free(-1.2, 1.2), "y": Param.free(-1.2, 1.2), "z": Param.free(-0.8, 1.2)})
    search.best.coverage, search.best.pose, [o.describe() for o in search.options]

WHY (Zach, 2026-12-05, replacing the 12-01 height-only mounting tool): "We basically want to position the
robot to maximize coverage within that workspace ... At most for the place of the robot arm you get 6 params,
which is the transform from like the robot base to the workspace ... that is really what we optimize", with
some of them fixed and the rest free, and "if you have multiple options that cover the workspace? - secondary
metrics could be like, as far / as close as possible (height wise) that still gives you the coverage". And
"switch between the workspace if its the reachable workspace, top down, hemisphere, dexterous (that makes a
huge difference to the placement)".

The model, all pure numpy:

- **The map** (`ReachGrid`): a saved reach result's grid points (a regular lattice in the arm's BASE frame)
  and, per point and per sampled orientation, whether a checked IK solution exists (``ReachMap.valid_mask``).
  Nothing is re-solved: every number comes from IK the library already checked.
- **The base pose**: 6 numbers, world -> base: x, y, z (m) and roll, pitch, yaw (rad; R = Rz(yaw) Ry(pitch)
  Rx(roll), the URDF convention). Each is a `Param`: fixed at a value, or free within bounds.
- **Coverage**: the box's sample points (a lattice every `step` m, `WorkBox.points`) moved into the base
  frame and looked up on the reach grid, NEAREST grid point (the voxel each falls in, the same cells the
  reach viewer draws). Outside the grid = not covered. Coverage = covered / all box points.
- **Workspace kinds** are nested (reachable ⊃ top-down ⊃ hemisphere ⊃ dexterous), so coverage under them is
  monotone. They are measured against the WORLD's approach (straight down, -Z, by default) moved into the
  base frame: a hanging or tilted arm is judged on what is top-down in the world, not on its own -Z.
  WHY recompute, not reuse the saved masks: the saved top-down / hemisphere masks are relative to the base's
  own approach axis; with roll or pitch ≠ 0 that is no longer world-down. The map stores every orientation's
  tool +Z, so the subsets are re-picked here:
    - top-down: the sampled approach direction(s) NEAREST to world-down in the base frame, every roll.
    - top-down, any roll: the same approach, at least one roll (a claw that picks at whatever yaw it can reach;
      added 2026-12-05 because "every roll" capped bam_fb_v2 at 20 % of a belt it reaches fully).
    - hemisphere: every sampled approach within 90° of world-down (in the base frame), every roll.
    - **Limit, stated, never hidden:** the map samples approaches on rings (UR5e URDF quick map: every 60°),
      so only some tilts have a sampled approach at the world's down. Both kinds need one within
      `ReachGrid.approach_tol_deg` (2°); otherwise the map has no data for that approach, and they fall back to
      dexterous (every sampled orientation works), the strictest claim it can back (and the kinds stay nested).
      WHY so strict (2026-12-05): with the nearest approach accepted at any error, the optimiser picked a base
      pitched 45° whose "top-down" was a sampled approach 32° off vertical, i.e. it exploited the sampling.
      `Placement.approach_error_deg` reports the gap; the viewer prints it.
    - dexterous: every sampled orientation (independent of the base pose).
    - A position-only arm claims no oriented kind: those cover nothing, explicitly.
- **Ranking**: the most covered points first; then the user's secondary: ``highest`` (base z as high as
  possible), ``lowest`` (as low as possible), or ``most margin`` (the mean, over the covered box points, of
  the fraction of ALL sampled orientations reachable there: `ReachMap.score("dexterous")`, a dexterity
  proxy); then margin breaks remaining ties.
- **Search**: a coarse grid over the free params, the best few DISTINCT cells as seeds, each refined by a
  shrinking local random search (lookups are cheap: ~20k poses x the box's points per optimise). The
  refined seeds are the `options` ("multiple options that cover the workspace"), best first.
- **Keep-out**: the base's origin may not sit inside the box grown by `keep_out` m (default 0.05): the arm
  is mounted beside, above or below its workspace, never in it. That is the only collision notion here;
  the arm's own FK/IK codes already carry its self-collision.

`mounting.py` (the 2026-12-01 planar height sweep over a `PlaneMap`) stays as the 2-D special case for arm
adapters that only produce a plane; this module supersedes it for any arm with a saved reach result.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .sampling import Box

KINDS = ("reachable", "top_down_any", "top_down", "hemisphere", "dexterous")
KIND_LABELS = {"reachable": "reachable", "top_down_any": "top down, any roll", "top_down": "top down", "hemisphere": "hemisphere", "dexterous": "dexterous"}
KIND_MEANINGS = {
    "reachable": "at least one sampled orientation has a checked IK solution",
    "top_down_any": "straight down (the world's -Z, moved into the base frame), at one sampled roll or more",
    "top_down": "straight down (the world's -Z, moved into the base frame), at every sampled roll",
    "hemisphere": "every sampled approach within 90° of straight down, at every roll",
    "dexterous": "every sampled orientation",
}
LEVEL_OF_KIND = {"reachable": 3, "top_down": 4, "hemisphere": 5, "dexterous": 6}  # codes.LEVEL_NAMES keys
PARAMS = ("x", "y", "z", "roll", "pitch", "yaw")
ANGLES = ("roll", "pitch", "yaw")
SECONDARY = ("highest", "lowest", "most margin")
WORLD_DOWN = (0.0, 0.0, -1.0)


# ============================================================================================ geometry
def rpy_matrices(rpy: np.ndarray) -> np.ndarray:
    """(..., 3) roll, pitch, yaw (rad) -> (..., 3, 3), R = Rz(yaw) Ry(pitch) Rx(roll) (URDF)."""
    rpy = np.asarray(rpy, float)
    r, p, y = rpy[..., 0], rpy[..., 1], rpy[..., 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    R = np.empty(rpy.shape[:-1] + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr
    R[..., 1, 0], R[..., 1, 1], R[..., 1, 2] = sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr
    R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = -sp, cp * sr, cp * cr
    return R


def pose_matrix(pose) -> np.ndarray:
    """(6,) x, y, z, roll, pitch, yaw (m, rad) -> 4x4 world <- base (maps base coordinates into the world)."""
    pose = np.asarray(pose, float)
    T = np.eye(4)
    T[:3, :3] = rpy_matrices(pose[3:6])
    T[:3, 3] = pose[:3]
    return T


@dataclass(frozen=True)
class WorkBox:
    """The workspace: a box in the world. `size` = (width along its x, length along its y, height along z), m;
    `center` in the world, m; `yaw` about the world z, rad."""

    size: tuple[float, float, float] = (0.6, 0.4, 0.2)
    center: tuple[float, float, float] = (0.0, 0.0, 0.1)
    yaw: float = 0.0

    @property
    def rotation(self) -> np.ndarray:
        return rpy_matrices(np.array([0.0, 0.0, self.yaw]))

    def local_points(self, step: float) -> np.ndarray:
        """(N, 3) sample points in the box's own frame (origin at its centre): `Box.grid`, which grows each
        side to a whole number of steps, never clips it."""
        return Box((0.0, 0.0, 0.0), tuple(float(s) for s in self.size)).grid(step)

    def points(self, step: float) -> np.ndarray:
        """(N, 3) sample points in the world."""
        return self.to_world(self.local_points(step))

    def to_world(self, local: np.ndarray) -> np.ndarray:
        return np.asarray(local, float) @ self.rotation.T + np.asarray(self.center, float)

    def to_local(self, world: np.ndarray) -> np.ndarray:
        return (np.asarray(world, float) - np.asarray(self.center, float)) @ self.rotation

    def contains(self, world: np.ndarray, grow: float = 0.0) -> np.ndarray:
        local = self.to_local(np.atleast_2d(world))
        return np.all(np.abs(local) <= np.asarray(self.size, float) / 2 + grow, axis=-1)

    def corners(self) -> np.ndarray:
        """(8, 3) world corners."""
        h = np.asarray(self.size, float) / 2
        local = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * h
        return self.to_world(local)

    def edges(self) -> np.ndarray:
        """(12, 2, 3) world edge segments, for drawing."""
        c = self.corners()
        pairs = [(a, b) for a in range(8) for b in range(a + 1, 8) if (a ^ b).bit_count() == 1]
        return np.stack([np.stack([c[a], c[b]]) for a, b in pairs])


# ============================================================================================ the map
@dataclass(frozen=True, eq=False)
class ReachGrid:
    """A reach result as a lookup table. `positions` (P, 3) lie on a lattice of spacing `step` in the BASE
    frame; `valid` (P, O): a checked IK solution exists at that point for that orientation; `approach_axes`
    (O, 3): each orientation's tool +Z in the base frame. `oriented` False = a position-only arm."""

    name: str
    positions: np.ndarray
    step: float
    valid: np.ndarray
    approach_axes: np.ndarray
    oriented: bool = True
    meta: dict = field(default_factory=dict)
    approach_tol_deg: float = 2.0  # top-down / hemisphere need a sampled approach this close to the world's down
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        pos = np.asarray(self.positions, float)
        origin = pos.min(0) if len(pos) else np.zeros(3)
        ijk = np.rint((pos - origin) / self.step).astype(np.int64)
        err = np.abs(pos - (origin + ijk * self.step)).max() if len(pos) else 0.0
        if err > 1e-3 * self.step:
            raise ValueError(f"{self.name}: grid points are not on a lattice of step {self.step:.4f} m (off by {err:.2e} m)")
        shape = ijk.max(0) + 1 if len(pos) else np.ones(3, np.int64)
        index = np.full(tuple(int(s) for s in shape), -1, np.int64)
        index[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = np.arange(len(pos))
        object.__setattr__(self, "_origin", origin)
        object.__setattr__(self, "_index", index)
        object.__setattr__(self, "margin", self.valid.mean(axis=1) if self.valid.size else np.zeros(len(pos)))

    # ------------------------------------------------------------------------- producers
    @classmethod
    def from_reach_map(cls, m, step: float | None = None, name: str | None = None) -> ReachGrid:
        from .overlay import infer_step

        return cls(name or m.arm_name, np.asarray(m.positions, float), float(step or infer_step(m.positions)),
                   np.asarray(m.valid_mask, bool), np.asarray(m.orientations.R, float)[:, :, 2], m.task != "position",
                   meta={"n_orientations": int(m.n_orientations), "orientations": m.orientations.describe()
                         if m.task != "position" else "position only"})

    @classmethod
    def from_result(cls, result) -> ReachGrid:
        if result.reach is None:
            raise ValueError(f"{result.arm_info['name']}: no reach map (a curve workspace): nothing to place")
        step = (result.config or {}).get("step")
        return cls.from_reach_map(result.reach, step, result.arm_info["name"])

    # ------------------------------------------------------------------------- lookups
    @property
    def reach_radius(self) -> float:
        """The farthest reachable grid point from the base origin, m."""
        ok = self.valid.any(axis=1)
        return float(np.linalg.norm(self.positions[ok], axis=1).max()) if ok.any() else 0.0

    def lookup(self, points_base: np.ndarray) -> np.ndarray:
        """(...) grid point index of the voxel each base-frame point falls in, -1 outside the grid."""
        p = np.asarray(points_base, float)
        ijk = np.rint((p - self._origin) / self.step).astype(np.int64)
        shape = np.asarray(self._index.shape)
        inside = np.all((ijk >= 0) & (ijk < shape), axis=-1)
        ijk = np.where(inside[..., None], ijk, 0)
        out = self._index[ijk[..., 0], ijk[..., 1], ijk[..., 2]]
        return np.where(inside, out, -1)

    def subset(self, kind: str, approach_base) -> tuple[np.ndarray | None, float]:
        """(the orientations the kind asks for, (O,) bool or None for "any one"; the approach error in deg:
        how far the nearest sampled approach is from `approach_base`, the world's down in the base frame)."""
        if kind not in KINDS:
            raise ValueError(f"kind {kind!r}; kinds are {KINDS}")
        a = np.asarray(approach_base, float)
        a = a / np.linalg.norm(a)
        ang = np.degrees(np.arccos(np.clip(self.approach_axes @ a, -1.0, 1.0)))
        err = float(ang.min()) if len(ang) else 0.0
        if kind == "reachable":
            return None, err
        if kind in ("top_down", "top_down_any"):
            return ang <= err + 1e-4, err
        if kind == "hemisphere":
            return ang <= 90.0 + 1e-4, err
        return np.ones(len(ang), bool), err

    def mask(self, kind: str, approach_base=WORLD_DOWN) -> np.ndarray:
        """(P,) bool: the grid points in that workspace kind, judged against `approach_base`. Top-down and
        hemisphere fall back to dexterous when no sampled approach is within `approach_tol_deg` of it (never
        overclaim: the map has no data for that approach, and every sampled orientation is the strictest claim it can
        back; it also keeps the kinds nested)."""
        if kind != "reachable" and not self.oriented:
            return np.zeros(len(self.positions), bool)  # explicit: a position-only arm claims no orientation
        sel, err = self.subset(kind, approach_base)
        if kind in ("top_down_any", "top_down", "hemisphere") and err > self.approach_tol_deg:
            return self.mask("dexterous")
        key = (kind, None if sel is None else sel.tobytes())
        if key not in self._cache:
            if sel is None:
                self._cache[key] = self.valid.any(axis=1)
            elif kind == "top_down_any":  # WHY (2026-12-05): a claw picks at whatever yaw it can; "every roll" capped bam_fb_v2 at 20 %
                self._cache[key] = self.valid[:, sel].any(axis=1)
            else:
                self._cache[key] = self.valid[:, sel].all(axis=1)
        return self._cache[key]

    def levels(self, approach_base=WORLD_DOWN) -> np.ndarray:
        """(P,) workspace level per grid point (codes.LEVEL_NAMES keys: 0, 3 reachable ... 6 dexterous)."""
        lv = np.where(self.mask("reachable"), 3, 0)
        if self.oriented:
            for kind in ("top_down", "hemisphere", "dexterous"):
                lv = np.where(self.mask(kind, approach_base), LEVEL_OF_KIND[kind], lv)
        return lv


# ============================================================================================ the problem
@dataclass(frozen=True)
class Param:
    """One base-pose number: fixed at `value`, or free within [lo, hi]. m for x/y/z, rad for angles."""

    value: float = 0.0
    is_free: bool = False
    lo: float = 0.0
    hi: float = 0.0

    @classmethod
    def fixed(cls, value: float) -> Param:
        return cls(float(value), False, float(value), float(value))

    @classmethod
    def free(cls, lo: float, hi: float, value: float | None = None) -> Param:
        lo, hi = float(min(lo, hi)), float(max(lo, hi))
        return cls((lo + hi) / 2 if value is None else float(value), True, lo, hi)


def default_params(grid: ReachGrid, box: WorkBox) -> dict[str, Param]:
    """x, y free within reach of the box (its extent grown by the arm's reach radius); z free from the box's
    floor up to its top plus the reach radius (WHY from the floor: the box usually stands on a table or is a
    belt, and an arm mounted under it would reach through it; widen the bounds to allow it); roll, pitch, yaw
    fixed at 0: an upright arm, placed anywhere around the box."""
    r = grid.reach_radius
    c, h = np.asarray(box.center, float), np.asarray(box.size, float) / 2
    return {"x": Param.free(c[0] - h[0] - r, c[0] + h[0] + r), "y": Param.free(c[1] - h[1] - r, c[1] + h[1] + r),
            "z": Param.free(c[2] - h[2], c[2] + h[2] + r), "roll": Param.fixed(0.0), "pitch": Param.fixed(0.0),
            "yaw": Param.fixed(0.0)}


@dataclass(frozen=True)
class Placement:
    """One base pose and how well it covers the box."""

    pose: np.ndarray  # (6,) x, y, z (m), roll, pitch, yaw (rad): world <- base
    covered: int  # box points in the kind
    total: int  # box points
    margin: float  # mean fraction of all sampled orientations reachable, over the covered points
    approach_error_deg: float  # nearest sampled approach vs the world's down, in the base frame
    kind: str
    secondary: str
    allowed: bool = True  # False: the base's origin is inside the box (keep-out)

    @property
    def coverage(self) -> float:
        return self.covered / self.total if self.total else 0.0

    @property
    def T(self) -> np.ndarray:
        return pose_matrix(self.pose)

    @property
    def secondary_value(self) -> float:
        return float(self.margin) if self.secondary == "most margin" else float(self.pose[2])

    def key(self) -> tuple[float, float, float]:
        return _keys(np.array([self.covered if self.allowed else -1]), self.pose[None], np.array([self.margin]),
                     self.secondary)[0]

    def describe(self) -> str:
        x, y, z = self.pose[:3]
        r, p, w = np.degrees(self.pose[3:])
        return (f"covers {self.coverage * 100:.1f} % ({self.covered}/{self.total}) · base x {x * 1000:+.0f} y {y * 1000:+.0f} "
                f"z {z * 1000:+.0f} mm · roll {r:+.0f}° pitch {p:+.0f}° yaw {w:+.0f}° · margin {self.margin:.2f}")


def _keys(covered: np.ndarray, poses: np.ndarray, margin: np.ndarray, secondary: str) -> list[tuple]:
    if secondary not in SECONDARY:
        raise ValueError(f"secondary {secondary!r}; one of {SECONDARY}")
    z = poses[:, 2]
    second = {"highest": z, "lowest": -z, "most margin": margin}[secondary]
    third = margin if secondary != "most margin" else z
    return list(zip(covered.astype(float), np.round(second, 9), np.round(third, 9)))


def _order(covered, poses, margin, secondary) -> np.ndarray:
    """Indices, best first: covered, then the secondary, then margin."""
    z = poses[:, 2]
    second = {"highest": z, "lowest": -z, "most margin": margin}[secondary]
    third = margin if secondary != "most margin" else z
    return np.lexsort((-np.round(third, 9), -np.round(second, 9), -covered))


def evaluate(grid: ReachGrid, box_points: np.ndarray, poses: np.ndarray, kind: str = "reachable",
             approach_world=WORLD_DOWN, box: WorkBox | None = None, keep_out: float = 0.05, chunk_points: int = 3_000_000):
    """Score many base poses at once. `poses` (C, 6); `box_points` (N, 3) world. Returns (covered (C,) int,
    margin (C,), approach error (C,) deg, allowed (C,) bool). `box` + `keep_out` forbid a base origin inside
    the box grown by `keep_out` m (allowed False there; covered is still the true count, ranking skips them)."""
    poses = np.atleast_2d(np.asarray(poses, float))
    pts = np.asarray(box_points, float)
    C, N = len(poses), len(pts)
    R = rpy_matrices(poses[:, 3:6])  # world <- base
    down = np.asarray(approach_world, float)
    approach_b = np.einsum("cji,j->ci", R, down)  # R^T down: the world's approach in each base frame
    covered = np.zeros(C, np.int64)
    margin = np.zeros(C)
    error = np.zeros(C)
    # group by the orientation subset the kind picks (it changes only at ring boundaries, so few groups)
    if kind not in KINDS:
        raise ValueError(f"kind {kind!r}; kinds are {KINDS}")
    if grid.oriented and len(grid.approach_axes):
        a = approach_b / np.linalg.norm(approach_b, axis=1, keepdims=True)
        ang = np.degrees(np.arccos(np.clip(a @ grid.approach_axes.T, -1.0, 1.0)))  # (C, O)
        error = ang.min(axis=1)
    if kind == "reachable" or not grid.oriented:
        group = np.zeros(C, np.int64)
        masks = grid.mask(kind)[None]
    else:
        sel = {"top_down": ang <= error[:, None] + 1e-4, "top_down_any": ang <= error[:, None] + 1e-4, "hemisphere": ang <= 90.0 + 1e-4,
               "dexterous": np.ones_like(ang, bool)}[kind]
        if kind != "dexterous":  # no sampled approach near the world's down: judged as dexterous (every orientation)
            sel = sel | (error > grid.approach_tol_deg)[:, None]
        uniq, group = np.unique(sel, axis=0, return_inverse=True)
        group = group.reshape(-1)
        rep = [int(np.flatnonzero(group == g)[0]) for g in range(len(uniq))]
        masks = np.stack([grid.mask(kind, approach_b[i]) for i in rep])  # (G, P)
    step = max(1, chunk_points // max(N, 1))
    for a in range(0, C, step):
        b = min(C, a + step)
        local = np.einsum("cji,cnj->cni", R[a:b], pts[None] - poses[a:b, None, :3])  # R^T (p - t)
        idx = grid.lookup(local)
        hit = idx >= 0
        safe = np.where(hit, idx, 0)
        inside = hit & masks[group[a:b, None], safe]
        covered[a:b] = inside.sum(axis=1)
        m = np.where(inside, grid.margin[safe], 0.0).sum(axis=1)
        margin[a:b] = np.where(covered[a:b] > 0, m / np.maximum(covered[a:b], 1), 0.0)
    allowed = np.ones(C, bool) if box is None else ~box.contains(poses[:, :3], keep_out)
    return covered, margin, error, allowed


def place(grid: ReachGrid, box: WorkBox, pose, *, kind: str = "reachable", secondary: str = "highest", step: float = 0.05,
          approach_world=WORLD_DOWN, keep_out: float = 0.05) -> Placement:
    """Score one base pose (6,)."""
    pts = box.points(step)
    cov, mar, err, ok = evaluate(grid, pts, np.asarray(pose, float)[None], kind, approach_world, box, keep_out)
    return Placement(np.asarray(pose, float), int(cov[0]), len(pts), float(mar[0]), float(err[0]), kind, secondary, bool(ok[0]))


def covered_mask(grid: ReachGrid, box_points: np.ndarray, pose, kind: str = "reachable", approach_world=WORLD_DOWN) -> np.ndarray:
    """(N,) bool: which box points (world) the arm covers from this base pose (for drawing the gaps)."""
    T = pose_matrix(pose)
    local = (np.asarray(box_points, float) - T[:3, 3]) @ T[:3, :3]
    idx = grid.lookup(local)
    approach_b = T[:3, :3].T @ np.asarray(approach_world, float)
    m = grid.mask(kind, approach_b)
    return (idx >= 0) & m[np.where(idx >= 0, idx, 0)]


@dataclass(frozen=True)
class Search:
    best: Placement
    options: list[Placement]  # the refined distinct seeds, best first (best is options[0])
    evaluated: int
    seconds: float
    free: tuple[str, ...]

    def ties(self, tol: float = 0.0) -> list[Placement]:
        """The options whose coverage is within `tol` (a fraction) of the best's."""
        return [o for o in self.options if o.coverage >= self.best.coverage - tol - 1e-12]


def optimise(grid: ReachGrid, box: WorkBox, *, params: Mapping[str, Param] | None = None, kind: str = "reachable",
             secondary: str = "highest", step: float = 0.05, approach_world=WORLD_DOWN, keep_out: float = 0.05,
             coarse: int = 4096, seeds: int = 6, samples: int = 256, rounds: int = 10, shrink: float = 0.6,
             seed: int = 0) -> Search:
    """Fill the free params with the best base pose. `params`: name -> `Param` (missing names: fixed at 0;
    None: `default_params`). Coarse grid of about `coarse` poses over the free params, then the best `seeds`
    distinct cells, each refined `rounds` times by `samples` random poses in a box shrinking by `shrink`."""
    t0 = time.perf_counter()
    if params is None:
        params = default_params(grid, box)
    ps = [params.get(n, Param.fixed(0.0)) for n in PARAMS]
    free = [i for i, p in enumerate(ps) if p.is_free and p.hi > p.lo]
    base = np.array([p.value for p in ps], float)
    for i, p in enumerate(ps):  # a free param with empty bounds is fixed at its bound
        if p.is_free and not p.hi > p.lo:
            base[i] = p.lo
    lo = np.array([ps[i].lo for i in free])
    hi = np.array([ps[i].hi for i in free])
    span = hi - lo
    pts = box.points(step)
    rng = np.random.default_rng(seed)
    n_eval = 0

    def run(free_values: np.ndarray):
        nonlocal n_eval
        poses = np.repeat(base[None], len(free_values), axis=0)
        if free:
            poses[:, free] = free_values
        cov, mar, err, ok = evaluate(grid, pts, poses, kind, approach_world, box, keep_out)
        n_eval += len(poses)
        return poses, np.where(ok, cov, -1), mar, err, ok  # a pose inside the keep-out ranks below every other

    if not free:
        poses, cov, mar, err, ok = run(np.zeros((1, 0)))
        best = Placement(poses[0], max(int(cov[0]), 0), len(pts), float(mar[0]), float(err[0]), kind, secondary, bool(ok[0]))
        return Search(best, [best], n_eval, time.perf_counter() - t0, ())

    d = len(free)
    n = max(2, int(np.floor(coarse ** (1.0 / d) + 1e-9)))
    axes = [np.linspace(lo[k], hi[k], n) for k in range(d)]
    grid_values = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)
    poses, cov, mar, err, ok = run(grid_values)
    order = _order(cov, poses, mar, secondary)
    spacing = span / (n - 1)
    # distinct seeds: skip any within one coarse cell (in every free dim) of a seed already taken
    picked: list[int] = []
    for i in order:
        if cov[i] < 0:
            continue
        if all(np.any(np.abs(grid_values[i] - grid_values[j]) > spacing * 1.01) for j in picked):
            picked.append(int(i))
        if len(picked) >= seeds:
            break
    if not picked:
        picked = [int(order[0])]

    refined = []
    for i in picked:
        c = grid_values[i].copy()
        c_pose = poses[i]
        h = spacing.copy()
        for _ in range(rounds):
            cand = np.clip(c + (rng.random((samples, d)) * 2 - 1) * h, lo, hi)
            cand = np.vstack([c[None], cand])
            p2, cv2, mr2, _, _ = run(cand)
            j = int(_order(cv2, p2, mr2, secondary)[0])
            c, c_pose = cand[j], p2[j]
            h = h * shrink
        refined.append(c_pose)
    poses, cov, mar, err, ok = run(np.array(refined)[:, free])
    order = _order(cov, poses, mar, secondary)
    options: list[Placement] = []
    for i in order:
        pl = Placement(poses[i], max(int(cov[i]), 0), len(pts), float(mar[i]), float(err[i]), kind, secondary, bool(ok[i]))
        if not pl.allowed:
            continue
        # two refined seeds that converged to the same place are one option
        if any(np.all(np.abs(pl.pose[free] - o.pose[free]) <= np.maximum(spacing * 0.5, 1e-9)) for o in options):
            continue
        options.append(pl)
    if not options:
        i = int(order[0])
        options = [Placement(poses[i], max(int(cov[i]), 0), len(pts), float(mar[i]), float(err[i]), kind, secondary, bool(ok[i]))]
    return Search(options[0], options, n_eval, time.perf_counter() - t0, tuple(PARAMS[i] for i in free))


def arm_posture(result, grid: ReachGrid, box: WorkBox, pose, kind: str = "reachable", approach_world=WORLD_DOWN):
    """A checked IK solution to draw the arm with: at the covered grid point nearest the box's centre (in the
    base frame), the working orientation closest to the world's approach. Returns (q, base-frame target
    position) or None when nothing in the box is covered."""
    reach = result.reach
    if reach is None:
        return None
    T = pose_matrix(pose)
    centre_b = (np.asarray(box.center, float) - T[:3, 3]) @ T[:3, :3]
    approach_b = T[:3, :3].T @ np.asarray(approach_world, float)
    pts_b = (box.points(min(box.size) / 4 if min(box.size) > 0 else 0.05) - T[:3, 3]) @ T[:3, :3]
    idx = grid.lookup(pts_b)
    m = grid.mask(kind, approach_b) if grid.oriented or kind == "reachable" else grid.mask("reachable")
    cand = np.unique(idx[(idx >= 0)])
    cand = cand[m[cand]] if len(cand) else cand
    if not len(cand):
        cand = np.nonzero(grid.mask("reachable"))[0]
        if not len(cand):
            return None
    p = int(cand[np.argmin(np.linalg.norm(grid.positions[cand] - centre_b, axis=1))])
    sols = reach.solutions(p)
    if not sols:
        return None
    o = min(sols, key=lambda s: -float(grid.approach_axes[s[0]] @ approach_b))
    return o[2], grid.positions[p]
