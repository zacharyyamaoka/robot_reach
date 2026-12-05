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
  is mounted beside, above or below its workspace, never in it.
- **Arm clear of the belt plane** (`clear_floor`, default ON; added 2026-12-05 after Optimise put bam_fb_v2's
  body THROUGH the belt): the scene is the box's floor plane, extended (the belt / table top the items sit on).
  A box point counts only if a checked IK solution reaches it (in the kind's orientations) with the arm's BODY
  at least `clearance` m (default 0) above that plane. The TOOL may touch it (picking at belt level puts the
  claw tips on the belt): the tool's parts are found generically, as the meshes (or skeleton points) whose pose relative
  to the tool frame (fk) is constant over a few stored solutions. Everything else is body, the base's own
  link included (the plane is infinite: a base below it is below the belt).
  How (`ArmBody`): per stored solution s, the body's points p_k(s) in the base frame (each measured mesh cut to
  its support points along 64 directions; measured 2026-12-05 against every vertex, the lowest point comes out
  at most 1.1 mm (bam_fb_v2) / 3.7 mm (UR5e) too high, never too low; the skeleton's points for an arm without
  meshes, exact: a segment's lowest point is an end). The world z of its lowest point for base
  pose (R, t) is t_z + min_k R[2,:]·p_k: it depends on roll and pitch only (constant over yaw and x, y), so it is
  computed once per tilt (one FK pass over every stored solution; level base: once, ever) and cached. Per
  (grid point, orientation), the best solution's value; per kind, the max over the orientations of an
  "any" kind (reachable, top down any roll) and the min over an "every" kind. Tilts are bucketed every
  `TILT_BUCKET_DEG` (0.5°); off a bucket the value is lowered by (farthest body point) x (angle off), so the
  bucket never over-claims. The arm's own FK/IK codes already carry its self-collision.
  **Limit:** a pass costs one FK over every stored solution (bam_fb_v2 fine ~3 s, UR5e fine ~15 s), so
  optimising with roll or pitch free pays that per 0.5° tilt bucket visited; level bases pay it once.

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
TILT_BUCKET_DEG = 0.5  # roll / pitch bucket of the body-clearance cache
SUPPORT_DIRECTIONS = 64  # per mesh, the vertices extreme along this many directions stand in for the mesh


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

    @property
    def floor_z(self) -> float:
        """World z of the box's floor (the belt / table top its items sit on): the box only yaws."""
        return float(self.center[2] - self.size[2] / 2)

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


# ============================================================================================ the arm's body
def _sphere_directions(n: int) -> np.ndarray:
    """(n, 3) unit directions spread evenly over the sphere (Fibonacci)."""
    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = k * np.pi * (3.0 - np.sqrt(5.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)


def _support_points(vertices: np.ndarray, n_dirs: int = SUPPORT_DIRECTIONS) -> np.ndarray:
    """The vertices that are extreme along `n_dirs` directions: a small stand-in for the mesh's hull (its min
    along any direction is within ~1.5 % of the mesh's size of the exact one, and never below it)."""
    v = np.asarray(vertices, float)
    if len(v) <= n_dirs:
        return v
    return v[np.unique(np.argmin(v @ _sphere_directions(n_dirs).T, axis=0))]


def _tool_constant(rel: np.ndarray, tol: float = 1e-5) -> np.ndarray:
    """rel (S, M, ...) poses or points relative to the tool frame over S samples -> (M,) bool: constant."""
    flat = rel.reshape(rel.shape[0], rel.shape[1], -1)
    return np.all(np.isfinite(flat), axis=(0, 2)) & (np.abs(flat - flat[:1]).max(axis=(0, 2)) <= tol)


@dataclass(eq=False)
class ArmBody:
    """The arm's body (everything but the tool) at every stored IK solution, reduced to what placement needs:
    per base tilt, the lowest body point of the best solution at each (grid point, orientation). Module
    docstring, "Arm clear of the belt plane"."""

    arm: object
    pose_of: np.ndarray  # (K,) p * O + o of each stored solution
    sol_q: np.ndarray  # (K, dof)
    n_positions: int
    n_orientations: int
    samples: int = 6
    chunk: int = 4096

    def __post_init__(self):
        arm = self.arm
        self.pose_of = np.asarray(self.pose_of, np.int64)
        rng = np.random.default_rng(0)
        pick = rng.choice(len(self.sol_q), min(self.samples, len(self.sol_q)), replace=False) if len(self.sol_q) else []
        q = np.asarray(self.sol_q, float)[np.sort(pick)]
        self.mode = "meshes" if (arm.meshes and arm.mesh_poses is not None) else "skeleton"
        self.cache: dict = {}
        self.radius = 0.0  # farthest body point from the base origin seen so far, m
        if self.mode == "meshes":
            index = arm.surface_parts()
            if len(q) >= 2:
                Tt, _ = arm.forward(q)
                Tm = np.asarray(arm.mesh_poses(q), float)[:, index]
                rel = np.einsum("sij,smjk->smik", np.linalg.inv(Tt), Tm)  # tool <- part
                tool = _tool_constant(rel)
            else:
                tool = np.zeros(len(index), bool)
            self.tool_meshes = [i for i, t in zip(index, tool) if t]
            self.body_meshes = [i for i, t in zip(index, tool) if not t]
            self.local = [_support_points(arm.meshes[i].vertices) for i in self.body_meshes]
            self.tool_parts = sorted({arm.meshes[i].part for i in self.tool_meshes})
            self.body_parts = sorted({arm.meshes[i].part for i in self.body_meshes})
        else:
            if len(q) >= 2:
                Tt, _ = arm.forward(q)
                pts = np.asarray(arm.chain(q), float)
                rel = np.einsum("sji,skj->ski", Tt[:, :3, :3], pts - Tt[:, None, :3, 3])
                tool = _tool_constant(rel)
            else:
                tool = np.zeros(np.asarray(arm.chain(np.zeros((1, arm.dof)))).shape[1], bool)
            self.body_points = np.flatnonzero(~tool)
            self.tool_parts = [f"skeleton point {i}" for i in np.flatnonzero(tool)]
            self.body_parts = [f"skeleton point {i}" for i in self.body_points]

    @classmethod
    def from_reach(cls, arm, reach) -> ArmBody:
        return cls(arm, reach.sol_index // reach.n_branches, reach.sol_q, reach.n_positions, reach.n_orientations)

    def describe(self) -> str:
        return (f"body: {len(self.body_parts)} part(s) ({self.mode}); tool, allowed on the plane: "
                f"{', '.join(self.tool_parts) or 'none found'}")

    def lowest_points(self, q: np.ndarray, up_base) -> np.ndarray:
        """(N,) the lowest body point's height along `up_base` (the world's up in the base frame), base origin
        = 0; -inf where FK fails."""
        q = np.atleast_2d(np.asarray(q, float))
        u = np.asarray(up_base, float)
        if self.mode == "meshes":
            if not self.body_meshes:
                return np.zeros(len(q))
            T = np.asarray(self.arm.mesh_poses(q), float)
            low = np.full(len(q), np.inf)
            reach = np.zeros(len(q))
            for i, v in zip(self.body_meshes, self.local):
                R, t = T[:, i, :3, :3], T[:, i, :3, 3]
                w = np.einsum("nji,j->ni", R, u)  # R^T u: the up direction in the mesh's frame
                low = np.minimum(low, (w @ v.T).min(axis=1) + t @ u)
                reach = np.maximum(reach, np.linalg.norm(t, axis=1) + float(np.linalg.norm(v, axis=1).max(initial=0.0)))
        else:
            pts = np.asarray(self.arm.chain(q), float)[:, self.body_points]
            low = (pts @ u).min(axis=1) if pts.shape[1] else np.zeros(len(q))
            reach = np.linalg.norm(pts, axis=2).max(axis=1) if pts.shape[1] else np.zeros(len(q))
        ok = np.isfinite(low)
        if ok.any():
            self.radius = max(self.radius, float(np.nanmax(np.where(ok, reach, 0.0))))
        return np.where(ok, low, -np.inf)

    def lowest(self, up_base) -> tuple[np.ndarray, np.ndarray]:
        """(per stored solution (K,), best per (grid point, orientation) (P, O), -inf where none) for the
        world's up `up_base` in the base frame. Cached by the exact direction."""
        u = np.asarray(up_base, float)
        key = tuple(np.round(u, 12))
        if key not in self.cache:
            per = np.empty(len(self.sol_q))
            for a in range(0, len(self.sol_q), self.chunk):
                per[a:a + self.chunk] = self.lowest_points(self.sol_q[a:a + self.chunk], u)
            best = np.full(self.n_positions * self.n_orientations, -np.inf)
            np.maximum.at(best, self.pose_of, per)
            self.cache[key] = (per, best.reshape(self.n_positions, self.n_orientations))
        return self.cache[key]


def tilt_bucket(roll: np.ndarray, pitch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Roll, pitch (rad) -> their `TILT_BUCKET_DEG` bucket (rad) and the angle between the world's up in the base
    frame at the true and the bucket tilt (rad)."""
    q = np.radians(TILT_BUCKET_DEG)
    rp = np.stack([np.round(np.asarray(roll, float) / q) * q, np.round(np.asarray(pitch, float) / q) * q], -1)
    exact = np.stack([np.asarray(roll, float), np.asarray(pitch, float)], -1)
    u_true, u_bucket = _up_in_base(exact), _up_in_base(rp)
    angle = np.arccos(np.clip(np.sum(u_true * u_bucket, axis=-1), -1.0, 1.0))
    return rp, angle


def _up_in_base(roll_pitch: np.ndarray) -> np.ndarray:
    """The world's +Z in the base frame, R[2, :], for R = Rz(yaw) Ry(pitch) Rx(roll) (independent of yaw)."""
    r, p = roll_pitch[..., 0], roll_pitch[..., 1]
    return np.stack([-np.sin(p), np.cos(p) * np.sin(r), np.cos(p) * np.cos(r)], -1)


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
    body: ArmBody | None = None  # the arm's body per stored solution (None: no arm, so the belt plane is not checked)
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
    def from_reach_map(cls, m, step: float | None = None, name: str | None = None, arm=None) -> ReachGrid:
        """`arm` (the map's own arm) gives the body for the belt-plane check; without it that check is skipped,
        and says so (`Placement.floor_checked`)."""
        from .overlay import infer_step

        return cls(name or m.arm_name, np.asarray(m.positions, float), float(step or infer_step(m.positions)),
                   np.asarray(m.valid_mask, bool), np.asarray(m.orientations.R, float)[:, :, 2], m.task != "position",
                   meta={"n_orientations": int(m.n_orientations), "orientations": m.orientations.describe()
                         if m.task != "position" else "position only"},
                   body=None if arm is None else ArmBody.from_reach(arm, m))

    @classmethod
    def from_result(cls, result) -> ReachGrid:
        if result.reach is None:
            raise ValueError(f"{result.arm_info['name']}: no reach map (a curve workspace): nothing to place")
        step = (result.config or {}).get("step")
        return cls.from_reach_map(result.reach, step, result.arm_info["name"], getattr(result, "arm", None))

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

    def body_low(self, kind: str, approach_base, roll_pitch) -> np.ndarray:
        """(P,) per grid point, the height (along the world's up, base origin = 0) of the lowest BODY point of the
        best checked solution the kind allows, for a base tilted by `roll_pitch` (rad; yaw and x, y do not
        matter): an "any orientation" kind (reachable, top down any roll) takes the max over its orientations,
        an "every orientation" kind the min. -inf where nothing qualifies. Needs `body`."""
        if self.body is None:
            raise ValueError(f"{self.name}: no arm body (build the grid with from_result / arm=...)")
        up = _up_in_base(np.asarray(roll_pitch, float))
        sel, err = self.subset(kind, approach_base)
        if kind in ("top_down_any", "top_down", "hemisphere") and err > self.approach_tol_deg:
            kind, sel = "dexterous", np.ones(len(self.approach_axes), bool)
        key = ("low", kind, None if sel is None else sel.tobytes(), tuple(np.round(up, 12)))
        if key not in self._cache:
            best = self.body.lowest(up)[1]
            if sel is None:
                low = best.max(axis=1)
            elif kind in ("reachable", "top_down_any"):
                low = best[:, sel].max(axis=1) if sel.any() else np.full(len(best), -np.inf)
            else:
                low = best[:, sel].min(axis=1) if sel.any() else np.full(len(best), -np.inf)
            self._cache[key] = low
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
    floor_z: float | None = None  # the belt plane the body must clear (world z, m); None = not asked
    clearance: float = 0.0  # m the body keeps above it
    floor_checked: bool = False  # True: the body was checked against it (False with floor_z: the grid has no arm body)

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
        clear = ("" if self.floor_z is None else " · arm clear of the belt plane" if self.floor_checked
                 else " · belt plane NOT checked (no arm body)")
        return (f"covers {self.coverage * 100:.1f} % ({self.covered}/{self.total}) · base x {x * 1000:+.0f} y {y * 1000:+.0f} "
                f"z {z * 1000:+.0f} mm · roll {r:+.0f}° pitch {p:+.0f}° yaw {w:+.0f}° · margin {self.margin:.2f}{clear}")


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
             approach_world=WORLD_DOWN, box: WorkBox | None = None, keep_out: float = 0.05, chunk_points: int = 3_000_000,
             floor_z: float | None = None, clearance: float = 0.0):
    """Score many base poses at once. `poses` (C, 6); `box_points` (N, 3) world. Returns (covered (C,) int,
    margin (C,), approach error (C,) deg, allowed (C,) bool). `box` + `keep_out` forbid a base origin inside
    the box grown by `keep_out` m (allowed False there; covered is still the true count, ranking skips them).
    `floor_z` (world z of the belt plane; None = off): a point counts only if a solution the kind allows keeps
    the arm's body at least `clearance` m above `floor_z` (module docstring; skipped when the grid has no body)."""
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
    check = floor_z is not None and grid.body is not None
    if check:  # the lowest body point, per (orientation-subset group, tilt bucket): constant over yaw and x, y
        rp, off = tilt_bucket(poses[:, 3], poses[:, 4])
        q = np.radians(TILT_BUCKET_DEG)
        pairs = np.column_stack([group, np.rint(rp / q).astype(np.int64)])
        _, body_group = np.unique(pairs, axis=0, return_inverse=True)
        body_group = body_group.reshape(-1)
        lows = np.stack([grid.body_low(kind, approach_b[i], rp[i]) for i in
                         (int(np.flatnonzero(body_group == g)[0]) for g in range(body_group.max() + 1))])  # (G2, P)
        # off a bucket, lower by (farthest body point) x (angle off): the bucket never over-claims
        need = float(floor_z) + float(clearance) - poses[:, 2] + off * grid.body.radius
    step = max(1, chunk_points // max(N, 1))
    for a in range(0, C, step):
        b = min(C, a + step)
        local = np.einsum("cji,cnj->cni", R[a:b], pts[None] - poses[a:b, None, :3])  # R^T (p - t)
        idx = grid.lookup(local)
        hit = idx >= 0
        safe = np.where(hit, idx, 0)
        inside = hit & masks[group[a:b, None], safe]
        if check:
            inside &= lows[body_group[a:b, None], safe] >= need[a:b, None]
        covered[a:b] = inside.sum(axis=1)
        m = np.where(inside, grid.margin[safe], 0.0).sum(axis=1)
        margin[a:b] = np.where(covered[a:b] > 0, m / np.maximum(covered[a:b], 1), 0.0)
    allowed = np.ones(C, bool) if box is None else ~box.contains(poses[:, :3], keep_out)
    return covered, margin, error, allowed


def place(grid: ReachGrid, box: WorkBox, pose, *, kind: str = "reachable", secondary: str = "highest", step: float = 0.05,
          approach_world=WORLD_DOWN, keep_out: float = 0.05, clear_floor: bool = True, clearance: float = 0.0) -> Placement:
    """Score one base pose (6,). `clear_floor`: the arm's body stays at least `clearance` m above the box's
    floor plane."""
    pts = box.points(step)
    floor = box.floor_z if clear_floor else None
    cov, mar, err, ok = evaluate(grid, pts, np.asarray(pose, float)[None], kind, approach_world, box, keep_out,
                                 floor_z=floor, clearance=clearance)
    return Placement(np.asarray(pose, float), int(cov[0]), len(pts), float(mar[0]), float(err[0]), kind, secondary, bool(ok[0]),
                     floor, float(clearance), floor is not None and grid.body is not None)


def covered_mask(grid: ReachGrid, box_points: np.ndarray, pose, kind: str = "reachable", approach_world=WORLD_DOWN,
                 floor_z: float | None = None, clearance: float = 0.0) -> np.ndarray:
    """(N,) bool: which box points (world) the arm covers from this base pose (for drawing the gaps); `floor_z`
    and `clearance` as in `evaluate`, so the red dots agree with the coverage."""
    T = pose_matrix(pose)
    local = (np.asarray(box_points, float) - T[:3, 3]) @ T[:3, :3]
    idx = grid.lookup(local)
    approach_b = T[:3, :3].T @ np.asarray(approach_world, float)
    m = grid.mask(kind, approach_b)
    safe = np.where(idx >= 0, idx, 0)
    out = (idx >= 0) & m[safe]
    if floor_z is not None and grid.body is not None:
        out &= _body_clear(grid, kind, approach_b, pose, floor_z, clearance)[safe]
    return out


def _body_clear(grid: ReachGrid, kind: str, approach_b, pose, floor_z: float, clearance: float) -> np.ndarray:
    """(P,) bool: per grid point, a solution the kind allows keeps the body at least `clearance` m above floor_z."""
    pose = np.asarray(pose, float)
    rp, off = tilt_bucket(pose[3], pose[4])
    low = grid.body_low(kind, approach_b, rp)
    return pose[2] + low - off * grid.body.radius >= floor_z + clearance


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
             seed: int = 0, clear_floor: bool = True, clearance: float = 0.0) -> Search:
    """Fill the free params with the best base pose. `params`: name -> `Param` (missing names: fixed at 0;
    None: `default_params`). Coarse grid of about `coarse` poses over the free params, then the best `seeds`
    distinct cells, each refined `rounds` times by `samples` random poses in a box shrinking by `shrink`.
    `clear_floor` / `clearance`: as in `place`."""
    t0 = time.perf_counter()
    floor = box.floor_z if clear_floor else None
    checked = floor is not None and grid.body is not None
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
        cov, mar, err, ok = evaluate(grid, pts, poses, kind, approach_world, box, keep_out, floor_z=floor, clearance=clearance)
        n_eval += len(poses)
        return poses, np.where(ok, cov, -1), mar, err, ok  # a pose inside the keep-out ranks below every other

    if not free:
        poses, cov, mar, err, ok = run(np.zeros((1, 0)))
        best = Placement(poses[0], max(int(cov[0]), 0), len(pts), float(mar[0]), float(err[0]), kind, secondary, bool(ok[0]),
                         floor, float(clearance), checked)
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
        pl = Placement(poses[i], max(int(cov[i]), 0), len(pts), float(mar[i]), float(err[i]), kind, secondary, bool(ok[i]),
                       floor, float(clearance), checked)
        if not pl.allowed:
            continue
        # two refined seeds that converged to the same place are one option
        if any(np.all(np.abs(pl.pose[free] - o.pose[free]) <= np.maximum(spacing * 0.5, 1e-9)) for o in options):
            continue
        options.append(pl)
    if not options:
        i = int(order[0])
        options = [Placement(poses[i], max(int(cov[i]), 0), len(pts), float(mar[i]), float(err[i]), kind, secondary, bool(ok[i]),
                             floor, float(clearance), checked)]
    return Search(options[0], options, n_eval, time.perf_counter() - t0, tuple(PARAMS[i] for i in free))


def arm_posture(result, grid: ReachGrid, box: WorkBox, pose, kind: str = "reachable", approach_world=WORLD_DOWN,
                clear_floor: bool = True, clearance: float = 0.0):
    """A checked IK solution to draw the arm with: at the covered grid point nearest the box's centre (in the
    base frame), the working orientation closest to the world's approach. With `clear_floor`, "covered"
    includes the belt plane and the solution is one whose body clears it (if none at that point does, the one
    whose body is highest). Returns (q, base-frame target position) or None when nothing in the box is covered."""
    reach = result.reach
    if reach is None:
        return None
    T = pose_matrix(pose)
    centre_b = (np.asarray(box.center, float) - T[:3, 3]) @ T[:3, :3]
    approach_b = T[:3, :3].T @ np.asarray(approach_world, float)
    pts_b = (box.points(min(box.size) / 4 if min(box.size) > 0 else 0.05) - T[:3, 3]) @ T[:3, :3]
    idx = grid.lookup(pts_b)
    m = grid.mask(kind, approach_b) if grid.oriented or kind == "reachable" else grid.mask("reachable")
    check = clear_floor and grid.body is not None
    if check:
        m = m & _body_clear(grid, kind if grid.oriented or kind == "reachable" else "reachable", approach_b, pose,
                            box.floor_z, clearance)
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
    if check:
        pose = np.asarray(pose, float)
        rp, off = tilt_bucket(pose[3], pose[4])
        lo = p * reach.n_orientations * reach.n_branches
        a, _ = np.searchsorted(reach.sol_index, [lo, lo + reach.n_orientations * reach.n_branches])
        low = grid.body.lowest(_up_in_base(rp))[0][a:a + len(sols)] - off * grid.body.radius
        clear = pose[2] + low >= box.floor_z + clearance
        if clear.any():
            sols = [sol for sol, c in zip(sols, clear) if c]
        else:
            sols = [sols[int(np.argmax(low))]]
    o = min(sols, key=lambda s: -float(grid.approach_axes[s[0]] @ approach_b))
    return o[2], grid.positions[p]


def body_lowest_z(grid: ReachGrid, q, pose) -> float:
    """World z of the lowest BODY point (tool excluded) of the arm at joints `q` with its base at `pose`: what the
    belt-plane check measures, for one posture (nan without an arm body)."""
    if grid.body is None:
        return float("nan")
    pose = np.asarray(pose, float)
    up = _up_in_base(pose[3:5])
    return float(pose[2] + grid.body.lowest_points(np.asarray(q, float)[None], up)[0])
