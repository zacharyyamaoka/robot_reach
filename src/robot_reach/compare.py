"""Compare finished reach analyses: N saved results, each at a base pose in ONE world frame, one workspace level at a
time for all of them (lock step). Pure numpy; the viewer is `compare_viewer.py`, the static atlas `plots.outline_atlas`.

    import robot_reach as reach

    cmp = reach.compare(["out/ur3e", "out/ur5e", "out/ur10e"])     # folders or loaded ReachResults; never re-analysed
    cmp.set_pose("ur10e", (1.2, 0, 0, 0, 0, 0))                      # x, y, z (m), roll, pitch, yaw (rad): the gizmo's value
    cmp.set_level("hemisphere")                                      # every robot switches together
    cmp.volumes()                                                    # {name: m^3} of its own voxels at that level
    cmp.box_coverage(reach.Box(center=(0.45, 0, 0.1), size=(0.6, 0.4, 0.2)))   # robots x levels, fraction of the box
    cmp.display()                                                    # the compare viewer (robot_reach.compare_viewer)

WHY a separate module and viewer (Zach, 2026-12-06): "The current viewer is all about a single reach analysis and
configuring it. When we compare, we're no longer doing the analysis — the input is finished analyses."
Recommendation it builds: reports/reach-compare-proposals-2026-12-06.html (box coverage + overlay shells + atlas).

The judgement, the same one robot_placement's view makes for its box (copied here, not imported: robot_placement is an
add-on that imports robot_reach, so robot_reach may not import it back; its tests/test_agreements.py keeps the two equal): a world point is moved into a robot's BASE frame and looked up on its saved lattice, NEAREST voxel;
outside the lattice = not reached. The oriented levels are judged against the WORLD's down moved into the base frame,
so a tilted base is judged on what is top-down in the world, not on its own -Z:
- reachable: at least one sampled orientation has a checked IK solution;
- top-down: every sampled roll of the sampled approach(es) nearest to world-down;
- hemisphere: every sampled approach within 90° of world-down, every roll;
- dexterous: every sampled orientation.
Top-down and hemisphere need a sampled approach within `approach_tol_deg` (2°) of world-down; otherwise the map has
no data for that approach and they fall back to dexterous, the strictest claim it can back (levels stay nested).
Nothing is re-solved: every voxel is an IK answer the library already checked.

Surfaces are traced around the voxels (each voxel a cube; `voxel_surface`), never a convex hull: the hull of the
UR5e's hemisphere level over-claimed +29 % volume and +82 % side-section area in the proposals, because reach is
concave (a hole around the first joint's axis).

Limit, stated (`edge_error`): robots on different grids (or moved off their lattice's phase) are compared by snapping
each world sample point to the robot's nearest voxel centre, so an edge can move by up to half that robot's step.
The measured worst snap distance is reported per robot; 0 means the comparison is exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .sampling import Box

LEVELS = ("reachable", "top_down", "hemisphere", "dexterous")
LEVEL_LABELS = {"reachable": "reachable", "top_down": "top-down", "hemisphere": "hemisphere", "dexterous": "dexterous"}
LEVEL_MEANINGS = {
    "reachable": "at least one sampled orientation has a checked IK solution",
    "top_down": "straight down (the world's -Z), at every sampled roll",
    "hemisphere": "every sampled approach within 90° of straight down, at every roll",
    "dexterous": "every sampled orientation",
}
WORLD_DOWN = (0.0, 0.0, -1.0)
# one colour per robot, colour-blind safe (Okabe-Ito, the proposals' palette), cycled past seven robots
PALETTE = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442")
AXES = ("x", "y", "z")


def hex_rgb(color: str) -> tuple[int, int, int]:
    h = color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def pose_matrix(pose) -> np.ndarray:
    """(6,) x, y, z, roll, pitch, yaw (m, rad) -> 4x4 world <- base. R = Rz(yaw) Ry(pitch) Rx(roll) (URDF)."""
    from robot_msgs.geometry.rotations import euler_to_matrix

    pose = np.asarray(pose, float)
    T = np.eye(4)
    T[:3, :3] = euler_to_matrix(pose[3], pose[4], pose[5])
    T[:3, 3] = pose[:3]
    return T


# ============================================================================================ one robot
@dataclass(frozen=True, eq=False)
class ReachVoxels:
    """One finished analysis as a lookup lattice. `positions` (P, 3) lie on a lattice of spacing `step` in the BASE
    frame; `valid` (P, O): a checked IK solution exists at that point for that orientation; `approach_axes` (O, 3):
    each orientation's tool +Z in the base frame. `oriented` False = a position-only arm (claims no oriented level)."""

    name: str
    positions: np.ndarray
    step: float
    valid: np.ndarray
    approach_axes: np.ndarray
    oriented: bool = True
    approach_tol_deg: float = 2.0
    _cache: dict = field(default_factory=dict, repr=False)
    # (3,) lattice spacing per axis (ReachConfig.step is per axis since 2026-12-06); None = `step` on every axis.
    # `step` stays the smallest axis's: the shared world lattice and every label read it.
    step_xyz: np.ndarray | None = None

    def __post_init__(self):
        xyz = np.broadcast_to(np.asarray(self.step if self.step_xyz is None else self.step_xyz, float), (3,)).copy()
        object.__setattr__(self, "step_xyz", xyz)
        pos = np.asarray(self.positions, float)
        origin = pos.min(0) if len(pos) else np.zeros(3)
        ijk = np.rint((pos - origin) / xyz).astype(np.int64)
        err = np.abs(pos - (origin + ijk * xyz)).max() if len(pos) else 0.0
        if err > 1e-3 * self.step:
            raise ValueError(f"{self.name}: grid points are not on a lattice of step {self.step:.4f} m (off by {err:.2e} m)")
        shape = ijk.max(0) + 1 if len(pos) else np.ones(3, np.int64)
        index = np.full(tuple(int(s) for s in shape), -1, np.int64)
        index[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = np.arange(len(pos))
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "ijk", ijk)

    @classmethod
    def from_result(cls, result, name: str | None = None) -> ReachVoxels:
        """From a `ReachResult` (its bubble map). WHY only these attributes (positions, valid_mask, orientations.R,
        task, config["step"]): the smallest coupling to the result's contract, so a change there is a small edit here."""
        m = result.reach
        label = name or result.arm_info.get("name", "robot")
        if m is None:
            raise ValueError(f"{label}: no reach map (a curve workspace): nothing to compare")
        config = result.config or {}
        step = config.get("step")
        if not step:
            from .overlay import infer_step

            step = infer_step(m.positions)
        xyz = (config.get("settings") or {}).get("step_xyz_m")  # result.v4: the per-axis voxel step
        oriented = m.task != "position"
        return cls(label, np.asarray(m.positions, float), float(np.min(xyz) if xyz else step), np.asarray(m.valid_mask, bool),
                   np.asarray(m.orientations.R, float)[:, :, 2] if oriented else np.zeros((m.n_orientations, 3)), oriented,
                   step_xyz=None if xyz is None else np.asarray(xyz, float))

    # ------------------------------------------------------------------ lookups
    def lookup(self, points_base: np.ndarray) -> np.ndarray:
        """(...) index of the voxel each base-frame point falls in (nearest lattice point), -1 outside the lattice."""
        p = np.asarray(points_base, float)
        ijk = np.rint((p - self.origin) / self.step_xyz).astype(np.int64)
        shape = np.asarray(self.index.shape)
        inside = np.all((ijk >= 0) & (ijk < shape), axis=-1)
        ijk = np.where(inside[..., None], ijk, 0)
        out = self.index[ijk[..., 0], ijk[..., 1], ijk[..., 2]]
        return np.where(inside, out, -1)

    def snap_error(self, points_base: np.ndarray) -> float:
        """Worst distance (m, per axis) between these base-frame points and the voxel centres they snap to, over the
        points inside the lattice: 0 = they sit on its voxel centres (exact)."""
        p = np.asarray(points_base, float).reshape(-1, 3)
        ijk = np.rint((p - self.origin) / self.step_xyz)
        inside = np.all((ijk >= 0) & (ijk < np.asarray(self.index.shape)), axis=-1)
        if not inside.any():
            return 0.0
        return float(np.abs(p[inside] - (self.origin + ijk[inside] * self.step_xyz)).max())

    def _approach_angles(self, approach_base) -> np.ndarray:
        a = np.asarray(approach_base, float)
        a = a / np.linalg.norm(a)
        return np.degrees(np.arccos(np.clip(self.approach_axes @ a, -1.0, 1.0)))

    def approach_error_deg(self, approach_base=WORLD_DOWN) -> float:
        """How far the nearest sampled approach is from `approach_base` (the world's down in the base frame), deg."""
        ang = self._approach_angles(approach_base)
        return float(ang.min()) if len(ang) else 0.0

    def mask(self, level: str, approach_base=WORLD_DOWN) -> np.ndarray:
        """(P,) bool: the lattice points at that level, judged against `approach_base` (see the module docstring)."""
        if level not in LEVELS:
            raise ValueError(f"level {level!r}; levels are {LEVELS}")
        if level == "reachable":
            key = ("reachable",)
            if key not in self._cache:
                self._cache[key] = self.valid.any(axis=1)
            return self._cache[key]
        if not self.oriented:
            return np.zeros(len(self.positions), bool)  # explicit: a position-only arm claims no orientation
        ang = self._approach_angles(approach_base)
        err = float(ang.min()) if len(ang) else 0.0
        if level == "dexterous" or err > self.approach_tol_deg:
            sel = np.ones(len(ang), bool)  # no data for that approach: the strictest claim the map can back
        elif level == "top_down":
            sel = ang <= err + 1e-4
        else:
            sel = ang <= 90.0 + 1e-4
        key = (level, sel.tobytes())
        if key not in self._cache:
            self._cache[key] = self.valid[:, sel].all(axis=1) if sel.any() else np.zeros(len(self.positions), bool)
        return self._cache[key]

    def occupancy(self, level: str, approach_base=WORLD_DOWN) -> np.ndarray:
        """(nx, ny, nz) bool over the lattice (index 'ij', voxel (0,0,0) at `origin`): the level's voxels."""
        vol = np.zeros(self.index.shape, bool)
        m = self.mask(level, approach_base)
        vol[self.ijk[m, 0], self.ijk[m, 1], self.ijk[m, 2]] = True
        return vol

    def volume_m3(self, level: str, approach_base=WORLD_DOWN) -> float:
        """The level's volume counted on the robot's own lattice (no resampling): voxels x step^3."""
        return float(self.mask(level, approach_base).sum()) * float(np.prod(self.step_xyz))

    @property
    def reach_radius(self) -> float:
        ok = self.valid.any(axis=1)
        return float(np.linalg.norm(self.positions[ok], axis=1).max()) if ok.any() else 0.0


def covered_mask(robot: ReachVoxels, world_points: np.ndarray, pose, level: str = "reachable",
                 approach_world=WORLD_DOWN) -> np.ndarray:
    """(N,) bool: which world points the robot reaches at `level` from base pose `pose` (6,). The placement view's
    `covered_mask` without its belt-plane check (the compare view has no belt), copied so robot_reach does not depend
    on its add-on robot_placement."""
    T = pose_matrix(pose)
    local = (np.asarray(world_points, float) - T[:3, 3]) @ T[:3, :3]
    idx = robot.lookup(local)
    approach_b = T[:3, :3].T @ np.asarray(approach_world, float)
    m = robot.mask(level, approach_b)
    safe = np.where(idx >= 0, idx, 0)
    return (idx >= 0) & m[safe]


# ============================================================================================ surfaces
def voxel_surface(occupancy: np.ndarray, origin, step, smooth: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The closed surface around a voxel set: every face between an occupied and an empty voxel (each voxel a cube of
    side `step` centred on its lattice point), outward-wound, shared corners merged. Returns (vertices (V, 3),
    triangles (F, 3) uint32); empty arrays when nothing is occupied.

    Unsmoothed it is exact: its enclosed volume is the voxel count x step^3 (`mesh_volume`), so it never over-claims.
    `smooth` > 0 runs that many Taubin passes (lambda 0.5, mu -0.53; Taubin 1995, a low-pass that barely shrinks) to
    round the stair steps for display; the numbers always come from the voxels, never from a smoothed mesh."""
    occ = np.asarray(occupancy, bool)
    if not occ.any():
        return np.zeros((0, 3)), np.zeros((0, 3), np.uint32)
    pad = np.pad(occ, 1)
    n = np.asarray(pad.shape) + 1  # corner lattice: corner k along an axis sits at origin + (k - 1.5) * step
    quads = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        lo = np.take(pad, np.arange(pad.shape[a] - 1), axis=a)
        hi = np.take(pad, np.arange(1, pad.shape[a]), axis=a)
        for sign, faces in ((1, lo & ~hi), (-1, ~lo & hi)):  # +a: occupied below, empty above; -a the reverse
            j = np.argwhere(faces)
            if not len(j):
                continue
            base = j.copy()
            base[:, a] += 1  # the face lies on corner plane j_a + 1
            corners = []
            for db, dc in ((0, 0), (1, 0), (1, 1), (0, 1)):  # counter-clockwise about +a (b x c = a)
                k = base.copy()
                k[:, b] += db
                k[:, c] += dc
                corners.append(k)
            if sign < 0:
                corners = corners[::-1]
            quads.append(np.stack(corners, axis=1))
    quads = np.concatenate(quads)  # (Q, 4, 3) corner indices
    keys = np.ravel_multi_index(quads.reshape(-1, 3).T, tuple(int(v) for v in n))
    uniq, inv = np.unique(keys, return_inverse=True)
    verts = np.stack(np.unravel_index(uniq, tuple(int(v) for v in n)), -1).astype(float)
    verts = np.asarray(origin, float) + (verts - 1.5) * np.broadcast_to(np.asarray(step, float), (3,))  # one step or per axis
    q = inv.reshape(-1, 4)
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.uint32)
    if smooth > 0:
        verts = taubin_smooth(verts, tris, smooth)
    return verts, tris


def taubin_smooth(verts: np.ndarray, tris: np.ndarray, passes: int, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Taubin's lambda|mu smoothing (umbrella Laplacian over the mesh edges), `passes` times."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]).astype(np.int64)
    e = np.unique(np.sort(e, axis=1), axis=0)
    deg = np.bincount(e.ravel(), minlength=len(verts)).astype(float)[:, None]
    v = np.asarray(verts, float).copy()
    for _ in range(int(passes)):
        for f in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, e[:, 0], v[e[:, 1]])
            np.add.at(acc, e[:, 1], v[e[:, 0]])
            v = v + f * (acc / np.maximum(deg, 1.0) - v)
    return v


def mesh_volume(verts: np.ndarray, tris: np.ndarray) -> float:
    """Enclosed volume of a closed, outward-wound triangle mesh (divergence theorem), m^3."""
    if not len(tris):
        return 0.0
    a, b, c = (np.asarray(verts, float)[tris[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def outline_segments(image: np.ndarray) -> np.ndarray:
    """(M, 2, 2) the boundary of a 2-D bool pixel image as unit-pixel edges, in pixel coordinates (pixel (i, j) spans
    [i - 0.5, i + 0.5] x [j - 0.5, j + 0.5]): exact to the pixels, holes included (marching squares on a binary image)."""
    img = np.pad(np.asarray(image, bool), 1)
    out = []
    d = img[1:, :] != img[:-1, :]  # an edge between rows i and i+1: at u = i + 0.5 (padded -1), across v = j
    i, j = np.nonzero(d)
    u = i - 0.5
    out.append(np.stack([np.stack([u, j - 1.5], -1), np.stack([u, j - 0.5], -1)], 1))
    d = img[:, 1:] != img[:, :-1]
    i, j = np.nonzero(d)
    v = j - 0.5
    out.append(np.stack([np.stack([i - 1.5, v], -1), np.stack([i - 0.5, v], -1)], 1))
    return np.concatenate(out).astype(float)


# ============================================================================================ N robots
@dataclass
class Coverage:
    """Robots x levels: the fraction of a box's sample points each robot reaches from its current base pose."""

    names: tuple[str, ...]
    levels: tuple[str, ...]
    fraction: np.ndarray  # (R, L)
    n_points: int
    step: float
    edge_error: dict[str, float]  # per robot, worst snap of a box point to its voxel centre, m

    def __getitem__(self, name: str) -> dict[str, float]:
        i = self.names.index(name)
        return {lv: float(self.fraction[i, k]) for k, lv in enumerate(self.levels)}

    def as_dict(self) -> dict[str, dict[str, float]]:
        return {n: self[n] for n in self.names}


@dataclass(eq=False)
class Comparison:
    """N finished analyses in one world: per robot a base pose; ONE level for all (lock step)."""

    robots: dict[str, ReachVoxels]
    poses: dict[str, np.ndarray]
    level: str = "reachable"
    colors: dict[str, str] = field(default_factory=dict)
    results: dict = field(default_factory=dict)  # name -> ReachResult (the viewer draws the arm from it)

    def __post_init__(self):
        for k, n in enumerate(self.robots):
            self.colors.setdefault(n, PALETTE[k % len(PALETTE)])
            self.poses[n] = np.asarray(self.poses.get(n, np.zeros(6)), float)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.robots)

    # ------------------------------------------------------------------ state
    def set_level(self, level: str) -> None:
        """Lock step: one level for every robot. There is no per-robot level on purpose."""
        if level not in LEVELS:
            raise ValueError(f"level {level!r}; levels are {LEVELS}")
        self.level = level

    def set_pose(self, name: str, pose) -> None:
        pose = np.asarray(pose, float).ravel()
        if pose.shape != (6,):
            pose = np.concatenate([pose, np.zeros(6 - len(pose))])[:6]
        self.poses[name] = pose

    def base_matrix(self, name: str) -> np.ndarray:
        return pose_matrix(self.poses[name])

    def approach_base(self, name: str) -> np.ndarray:
        """The world's down in this robot's base frame (what its oriented levels are judged against)."""
        return self.base_matrix(name)[:3, :3].T @ np.asarray(WORLD_DOWN, float)

    def mask(self, name: str, level: str | None = None) -> np.ndarray:
        return self.robots[name].mask(level or self.level, self.approach_base(name))

    def volumes(self, level: str | None = None) -> dict[str, float]:
        """Per robot, the level's volume on its own lattice (m^3)."""
        return {n: self.robots[n].volume_m3(level or self.level, self.approach_base(n)) for n in self.names}

    def approach_errors(self) -> dict[str, float]:
        return {n: self.robots[n].approach_error_deg(self.approach_base(n)) for n in self.names}

    # ------------------------------------------------------------------ geometry
    def shell(self, name: str, level: str | None = None, smooth: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """The level's surface around this robot's voxels, in its BASE frame (`voxel_surface`)."""
        r = self.robots[name]
        return voxel_surface(r.occupancy(level or self.level, self.approach_base(name)), r.origin, r.step_xyz, smooth)

    def world_points(self, name: str, level: str | None = "reachable") -> np.ndarray:
        r = self.robots[name]
        pts = r.positions if level is None else r.positions[self.mask(name, level)]
        T = self.base_matrix(name)
        return pts @ T[:3, :3].T + T[:3, 3]

    @property
    def step(self) -> float:
        """The shared world lattice's spacing: the finest robot's step (a coarser robot is snapped, `edge_error`)."""
        return min(r.step for r in self.robots.values())

    def bounds(self, pad: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """World bounding box of every robot's reachable voxels at its pose (grown by `pad`, default one step)."""
        pts = np.concatenate([self.world_points(n) for n in self.names] or [np.zeros((1, 3))])
        if not len(pts):
            pts = np.zeros((1, 3))
        pad = self.step if pad is None else pad
        return pts.min(0) - pad, pts.max(0) + pad

    @property
    def anchor(self) -> np.ndarray:
        """Where the shared lattice is phased: the world position of the finest robot's first voxel centre (the first
        such robot). WHY: then that robot is judged on its own voxel centres (edge error 0 while its base is unrotated),
        and robots on the same grid at the same base are exact too; anything else is snapped and says by how much."""
        n = min(self.names, key=lambda m: self.robots[m].step)
        T = self.base_matrix(n)
        return T[:3, :3] @ self.robots[n].origin + T[:3, 3]

    def lattice_axes(self, step: float | None = None) -> list[np.ndarray]:
        """The shared world lattice per axis: `anchor` + multiples of `step` (default `self.step`) over `bounds`."""
        step = step or self.step
        lo, hi = self.bounds()
        a0 = self.anchor
        return [a0[a] + np.arange(np.floor((lo[a] - a0[a]) / step), np.ceil((hi[a] - a0[a]) / step) + 1) * step for a in range(3)]

    def edge_error(self, world_points: np.ndarray | None = None) -> dict[str, float]:
        """Per robot, the worst distance (m) between the world sample points and the voxel centres they snap to (over
        the points inside its lattice). Default points: the shared world lattice. 0 = exact."""
        if world_points is None:
            xs, ys, zs = self.lattice_axes()
            world_points = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
        out = {}
        for n in self.names:
            T = self.base_matrix(n)
            out[n] = self.robots[n].snap_error((np.asarray(world_points, float) - T[:3, 3]) @ T[:3, :3])
        return out

    def occupancy(self, points: np.ndarray, level: str | None = None) -> dict[str, np.ndarray]:
        """{name: (N,) bool}: which world points each robot reaches at the level (lock step: one level for all)."""
        lv = level or self.level
        return {n: covered_mask(self.robots[n], points, self.poses[n], lv) for n in self.names}

    def section(self, axis: str, offset: float, level: str | None = None, step: float | None = None) -> dict:
        """A world plane perpendicular to `axis` ("x" / "y" / "z") at `offset` m, sampled on the shared lattice.
        Returns {"u": axis values, "v": axis values, "axes": (u, v) names, "images": {name: (nu, nv) bool},
        "outlines": {name: (M, 2, 3) world segments}, "edge_error": {name: m}}."""
        a = AXES.index(axis)
        ua, va = [k for k in range(3) if k != a]
        step = step or self.step
        axes = self.lattice_axes(step)
        u, v = axes[ua], axes[va]
        U, V = np.meshgrid(u, v, indexing="ij")
        pts = np.zeros((U.size, 3))
        pts[:, ua], pts[:, va], pts[:, a] = U.ravel(), V.ravel(), float(offset)
        occ = self.occupancy(pts, level)
        images, outlines = {}, {}
        for n in self.names:
            img = occ[n].reshape(U.shape)
            images[n] = img
            seg = outline_segments(img)  # pixel coordinates
            w = np.zeros(seg.shape[:2] + (3,))
            w[..., ua] = u[0] + seg[..., 0] * step
            w[..., va] = v[0] + seg[..., 1] * step
            w[..., a] = float(offset)
            outlines[n] = w
        return {"u": u, "v": v, "axes": (AXES[ua], AXES[va]), "images": images, "outlines": outlines,
                "edge_error": self.edge_error(pts)}

    def box_coverage(self, box: Box, step: float = 0.025, levels=LEVELS) -> Coverage:
        """Robots x levels: the fraction of `box`'s sample points (an axis-aligned world box, `Box.grid(step)`) each
        robot reaches from its current base pose. The placement view's judgement, N times; nothing re-solved."""
        pts = box.grid(step)
        frac = np.zeros((len(self.names), len(levels)))
        for i, n in enumerate(self.names):
            for k, lv in enumerate(levels):
                frac[i, k] = covered_mask(self.robots[n], pts, self.poses[n], lv).mean() if len(pts) else 0.0
        return Coverage(self.names, tuple(levels), frac, len(pts), float(step), self.edge_error(pts))

    def label_rgb(self, name: str) -> tuple[int, int, int]:
        return hex_rgb(self.colors[name])

    def display(self, **kwargs):
        """Open the compare viewer (blocks until Ctrl-C unless block=False)."""
        from .compare_viewer import CompareViewer

        block = kwargs.pop("block", True)
        viewer = CompareViewer(self, **kwargs)
        if block:
            viewer.run()
        return viewer


def _name_of(item, fallback: str) -> str:
    if isinstance(item, (str, Path)):
        return Path(item).name
    return str(getattr(item, "arm_info", {}).get("name") or fallback)


def compare(results, *, poses: dict | None = None, level: str = "reachable", colors: dict | None = None,
            rebuild_arm: bool = True) -> Comparison:
    """N finished analyses -> a `Comparison`. `results`: saved folders and/or loaded `ReachResult`s (a list, or a
    {name: result_or_folder} dict). Names: the dict keys, else a folder's name, else the arm's name (made unique).
    `poses`: {name: (x, y, z, roll, pitch, yaw)}, default every base at the origin (its normal location).
    Never runs `analyze`."""
    from .analyze import load

    items = list(results.items()) if isinstance(results, dict) else [(None, r) for r in results]
    loaded: dict = {}
    for k, (key, item) in enumerate(items):
        name = key or _name_of(item, f"robot{k + 1}")
        base, i = name, 2
        while name in loaded:
            name, i = f"{base} ({i})", i + 1
        loaded[name] = load(item, rebuild_arm=rebuild_arm) if isinstance(item, (str, Path)) else item
    if len(loaded) < 1:
        raise ValueError("compare needs at least one result")
    robots = {n: ReachVoxels.from_result(r, n) for n, r in loaded.items()}
    cmp = Comparison(robots, {n: np.asarray((poses or {}).get(n, np.zeros(6)), float) for n in robots}, colors=dict(colors or {}),
                     results=loaded)
    cmp.set_level(level)
    return cmp
