"""Named point sets: generators make points, one analysis checks them all.

    import robot_reach as reach
    from robot_reach import points
    from robot_reach.robots import ur5e

    arm = ur5e()
    belt = reach.Box(center=(0.70, 0.0, 0.0), size=(0.4, 0.8, 0.2))
    result = reach.analyze(arm, points=[
        points.lattice("belt", belt, step=0.025),                  # a region: re-analysed densely, not looked up
        points.point("drop_bin", (0.30, -0.45, 0.30)),             # every orientation of the analysis' set
        points.pose("pick/01", tool_pose),                         # only its own orientation
    ])
    result.points["belt"].levels()                                 # one ReachMap per named set ("bubble" = result.reach)
    result.workspace("belt").top_down.only(elbow="up").sample_pairs(100, rng)
    more = result.with_points(points.lattice("belt_fine", belt, step=0.010))   # a NEW result; this one is untouched

A `PointSet` is named positions, asked with the analysis' ONE orientation set. A pose is one position with only its
own orientation: a tiny analysis of its own, one orientation. A region is not data: it is a generator (`lattice`) that
makes a lattice at its own step. The bubble is the same kind of generator (FK cloud -> fitted shape -> lattice).

WHY one orientation set per analysis, no per-set override (Zach, 2026-12-06: "if we want a new set of orientations
that is a different reach analysis; each analysis = a bunch of points, same orientations at each"): levels compare
across sets only when every set was asked the same orientations. A different set of orientations is
`reach.analyze(arm, orientations=...)`, a separate result.

WHY named sets kept apart (docs/proposals/point-sets-2026-12-06.md, option B; v1 merged its ROI / POI points into one
cloud): show/hide and per-set numbers need the names. Sets are saved as `sets/<name>.reach.npz` next to the bubble's
`reach.reach.npz`, each an ordinary reach map file. Defaults taken from the proposal (Zach's 12-06 note): one set per
named pose (`pick/01` groups by prefix), a point of interest is a point unless `as_pose=True`, the verb is
`analyze(points=)` + `with_points` (`add_points` is an alias).

Named things are read from where they already live (duck-typed, never imported): robot_msgs `NamedPose`
(`from_named_poses`), and a description's `PointOfInterest` / `RegionOfInterest` (`from_interests`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from .generators import frames as _frames
from .generators import points as _points
from .orientations import OrientationSet
from .sampling import Box, fit_grid, fk_cloud

BUBBLE = "bubble"  # the default analysis' own set: `analyze()`'s grid, saved as reach.reach.npz
GRID_SHAPES = ("box", "sphere", "cylinder", "hull")
_SEGMENT = re.compile(r"[A-Za-z0-9_\-+. ]+")


def check_name(name: str) -> str:
    """A set name is also its file name under `sets/`: segments of letters, digits, `_ - + . space`, joined by `/`
    (`pick/01` groups by prefix). Never empty, never `..`, never a leading dot or a surrounding space."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"a point set needs a name, got {name!r}")
    for segment in name.split("/"):
        if not _SEGMENT.fullmatch(segment) or segment.startswith(".") or segment != segment.strip():
            raise ValueError(f"point set name {name!r}: each '/'-separated part is letters, digits, '_-+. ' "
                             "(no leading dot or surrounding spaces)")
    return name


@dataclass(frozen=True, eq=False)
class PointSet:
    """Named positions (P, 3) in the arm's base frame, m. Knows nothing about what made it: `source` records it
    (provenance only, never read to solve).

    `orientations` is None for every set but a pose: None = the analysis' shared orientation set. A pose
    (`points.pose`) is ONE position with ONE orientation, its own. Anything else with its own orientations is a
    different analysis (`reach.analyze(arm, orientations=...)`), so it is refused here."""

    name: str
    positions: np.ndarray
    source: dict = field(default_factory=dict)
    orientations: OrientationSet | None = None

    def __post_init__(self) -> None:
        check_name(self.name)
        positions = np.asarray(self.positions, float).reshape(-1, 3)
        if not len(positions) or not np.all(np.isfinite(positions)):
            raise ValueError(f"point set {self.name!r}: positions must be finite and not empty")
        object.__setattr__(self, "positions", positions)
        if self.orientations is not None and (len(positions) != 1 or len(self.orientations) != 1):
            raise ValueError(
                f"point set {self.name!r}: only a pose (one position, one orientation) brings its own orientation; "
                f"got {len(positions)} positions x {len(self.orientations)} orientations. Each analysis asks ONE "
                "orientation set at every point: run another `reach.analyze(arm, orientations=...)` for a different one")

    @property
    def kind(self) -> str:
        """"pose" (its own one orientation) or "points" (the analysis' shared set)."""
        return "pose" if self.orientations is not None else "points"

    @property
    def step(self) -> float | None:
        """The lattice step (m) when a generator recorded one: the voxel size it is drawn and sampled at."""
        value = self.source.get("step_m")
        return None if value is None else float(value)

    def __len__(self) -> int:
        return len(self.positions)

    def __repr__(self) -> str:
        step = f" @ {self.step * 1000:.0f} mm" if self.step else ""
        return f"PointSet({self.name!r}, {len(self)} {'pose' if self.kind == 'pose' else 'points'}{step}, {self.source.get('generator', '?')})"


# ================================================================================ generators: anything -> PointSet
def grid_for_cloud(cloud_points: np.ndarray, *, step: float | None = None, steps_across: int | None = None,
                   grid_shape: str = "auto", box: Box | None = None) -> dict:
    """The bubble's grid from an FK cloud: the bounding-box lattice kept inside the tightest of box / sphere /
    cylinder / hull, padded one step (`sampling.fit_grid`). `step` defaults to the longest side / `steps_across`
    (18 in 3-D, 40 on a plane). Returns positions plus everything `analyze()` records in `config["settings"]`."""
    bbox = Box.around(cloud_points) if box is None else box
    extent = float(np.max(bbox.size))
    grid_dims = 3 - int(np.sum(np.asarray(bbox.size) == 0))
    if step is None:
        step = extent / (steps_across or (40 if grid_dims <= 2 else 18))
    shapes = GRID_SHAPES if grid_shape == "auto" else (grid_shape,)
    positions, shape, shape_counts = fit_grid(cloud_points, step, shapes=shapes, box=box)
    lattice = [int(len(np.unique(np.round(bbox.grid(step)[:, a], 9)))) for a in range(3)]
    return {"positions": positions, "step": float(step), "shape": shape, "shape_counts": shape_counts, "lattice": lattice,
            "bbox": bbox, "grid_dims": grid_dims, "auto": grid_shape == "auto" and box is None}


def bubble(arm, *, step: float | None = None, steps_across: int | None = None, grid_shape: str = "auto", box: Box | None = None,
           n_fk: int = 20_000, seed: int = 0) -> PointSet:
    """The default analysis as a generator: FK cloud -> tightest fitted shape -> lattice, exactly the grid
    `analyze()` builds (same arguments, same numbers). All you set is the resolution (Zach, 2026-11-23: "the entire
    point is to do a full workspace analysis"); custom shapes are other sets.

    Passed to `analyze(points=[bubble(arm, steps_across=24), ...])` it IS the bubble's grid."""
    grid = grid_for_cloud(fk_cloud(arm, n_fk, seed=seed).points, step=step, steps_across=steps_across, grid_shape=grid_shape, box=box)
    return PointSet(BUBBLE, grid["positions"], _bubble_source(grid, n_fk=n_fk, seed=seed))


def _bubble_source(grid: dict, *, n_fk: int, seed: int) -> dict:
    shape = grid["shape"]
    return {"generator": "bubble", "step_m": grid["step"], "grid_shape": shape.kind, "grid_shape_text": shape.describe(),
            "grid_shape_auto": grid["auto"], "grid_shape_points": grid["shape_counts"], "lattice": grid["lattice"],
            "box": {"center": [float(v) for v in grid["bbox"].center], "size": [float(v) for v in grid["bbox"].size]},
            "grid_shape_json": shape.to_json(), "n_fk": n_fk, "seed": seed}


def lattice(name: str, box, step: float, *, pose=None) -> PointSet:
    """A region: a box re-sampled at its own `step` (m), a dense re-analysis, never a lookup in the coarse bubble.

    `box` is anything with `center` and `size` (a `reach.Box`). With `pose` (4x4), the box's centre and size are in
    the pose's frame (a yawed belt, a tilted table): one box type with a pose, like a description's RegionOfInterest."""
    center = tuple(float(v) for v in box.center)
    size = tuple(float(v) for v in box.size)
    if pose is None:
        positions = Box(center, size).grid(step)
    else:
        positions = _points.posed(_points.box_lattice(size, step, center), np.asarray(pose, float))
    source = {"generator": "lattice", "box": {"center": list(center), "size": list(size)}, "step_m": float(step)}
    if pose is not None:
        source["pose"] = np.asarray(pose, float).round(9).tolist()
    return PointSet(name, positions, source)


def point(name: str, xyz) -> PointSet:
    """One position (3,), or several (N, 3), each asked every orientation of the analysis' set (fair levels)."""
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    return PointSet(name, xyz, {"generator": "point", "xyz": xyz.round(9).tolist() if len(xyz) > 1 else xyz[0].round(9).tolist()})


def pose(name: str, tool_pose, approach=(0.0, 0.0, -1.0)) -> PointSet:
    """One exact tool pose (4x4, the tool's +Z is the approach): its position and ONLY its orientation. Its answer is
    OK or a code, every IK solution and its configuration; it has no levels (levels need an orientation SET)."""
    tool_pose = np.asarray(tool_pose, float)
    if tool_pose.shape != (4, 4):
        raise ValueError(f"pose {name!r}: a 4x4 tool pose, got shape {tool_pose.shape}; several poses are `poses(prefix, ...)`")
    own = OrientationSet.from_rotations(tool_pose[None, :3, :3], approach)
    return PointSet(name, tool_pose[None, :3, 3], {"generator": "pose", "tool_pose": tool_pose.round(9).tolist()}, own)


def poses(prefix: str, tool_poses, names: Iterable[str] | None = None, approach=(0.0, 0.0, -1.0)) -> list[PointSet]:
    """K tool poses (K, 4, 4) -> K pose sets named `prefix/01`, `prefix/02`, ... (or `prefix/<name>`): one set per
    pose, grouped by the prefix (the proposal's default: a set keeps ONE orientation set)."""
    tool_poses = np.asarray(tool_poses, float).reshape(-1, 4, 4)
    labels = list(names) if names is not None else [f"{i + 1:02d}" for i in range(len(tool_poses))]
    if len(labels) != len(tool_poses):
        raise ValueError(f"{len(labels)} names for {len(tool_poses)} poses")
    return [pose(f"{prefix}/{label}", T, approach) for label, T in zip(labels, tool_poses)]


def from_named_poses(named_poses, arm, *, prefix: str = "named") -> list[PointSet]:
    """robot_msgs `NamedPose`s (duck-typed) -> one pose set each, `prefix/<name>`. A Cartesian one (`tool_pose`) is
    asked as that tool pose; a joint one as FK of its joints, so the re-checks (limits, round trip, collision) still
    apply. Joints are matched to the arm by name."""
    out = []
    for named in named_poses:
        tool_pose = getattr(named, "tool_pose", None)
        if tool_pose is not None:
            T = np.asarray(tool_pose.pose.to_matrix() if hasattr(tool_pose, "pose") else tool_pose.to_matrix(), float)
            source = {"generator": "named_pose", "name": named.name, "from": "tool_pose"}
        else:
            by_name = dict(zip(named.joint_names, np.asarray(named.positions, float)))
            missing = [j for j in arm.joint_names if j not in by_name]
            if missing:
                raise ValueError(f"named pose {named.name!r} has no value for joints {missing}")
            q = np.array([[by_name[j] for j in arm.joint_names]])
            T, ok = arm.forward(q)
            if not bool(np.asarray(ok).reshape(-1)[0]):
                raise ValueError(f"named pose {named.name!r}: the arm's FK fails at its joints")
            T = np.asarray(T, float)[0]
            source = {"generator": "named_pose", "name": named.name, "from": "joints", "q_rad": q[0].round(9).tolist()}
        made = pose(f"{prefix}/{named.name}", T)
        out.append(PointSet(made.name, made.positions, {**made.source, **source}, made.orientations))
    return out


def from_interests(description, base_from_parent, *, step: float = 0.025, as_pose: bool = False) -> list[PointSet]:
    """A description's interests (duck-typed: `.interests` or the iterable itself) -> sets in the arm's base frame.

    - a point of interest (`xyz`, `rpy`, `radius`) -> `point(name, xyz)`; with `as_pose=True` -> `pose(...)` with its
      rpy as the tool orientation (the default reads rpy as frame placement: POIs are drawn as spheres);
    - a region of interest (`xyz`, `rpy`, `size`) -> `lattice(name, box, step, pose=its pose)`.

    Frames are explicit: interests are in their `parent` frame, sets in the arm base. `base_from_parent` is one 4x4
    (every interest's parent) or {parent frame name: 4x4}."""
    from robot_msgs.geometry.rotations import euler_to_matrix

    interests = getattr(description, "interests", description)
    out = []
    for interest in interests:
        parent = getattr(interest, "parent", "")
        if isinstance(base_from_parent, Mapping):
            if parent not in base_from_parent:
                raise ValueError(f"interest {interest.name!r}: no transform for its parent frame {parent!r}")
            to_base = np.asarray(base_from_parent[parent], float)
        else:
            to_base = np.asarray(base_from_parent, float)
        local = _frames.pose(euler_to_matrix(*np.asarray(interest.rpy, float)), np.asarray(interest.xyz, float))
        in_base = to_base @ local
        provenance = {"interest": interest.name, "parent": parent}
        if hasattr(interest, "size"):
            made = lattice(interest.name, Box((0.0, 0.0, 0.0), tuple(float(v) for v in interest.size)), step, pose=in_base)
        elif as_pose:
            made = pose(interest.name, in_base)
        else:
            made = point(interest.name, in_base[:3, 3])
        out.append(PointSet(made.name, made.positions, {**made.source, **provenance}, made.orientations))
    return out


def flatten(sets) -> list[PointSet]:
    """PointSets, or lists of them (what `poses` / `from_named_poses` return), in order; duplicate names refused."""
    out = []
    for item in ([sets] if isinstance(sets, PointSet) else sets):
        out.extend(flatten(item) if not isinstance(item, PointSet) else [item])
    names = [s.name for s in out]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"point set names must be unique, repeated: {dupes}")
    return out


__all__ = ["BUBBLE", "PointSet", "bubble", "check_name", "flatten", "from_interests", "from_named_poses", "grid_for_cloud",
           "lattice", "point", "pose", "poses"]
