"""Named position sets: generators make positions, one analysis asks every orientation at every one of them.

    import robot_reach as reach
    from robot_reach import points
    from robot_reach.robots import ur5e

    arm = ur5e()
    belt = reach.Box(center=(0.70, 0.0, 0.0), size=(0.4, 0.8, 0.2))
    result = reach.analyze(arm, positions=[
        points.lattice("belt", belt, step=0.025),                  # a region: re-analysed densely, not looked up
        points.point("drop_bin", (0.30, -0.45, 0.30)),             # one position (or several)
    ], orientations=reach.OrientationSet.sample())                 # ONE set, asked at every position of every set
    result.points["belt"].levels()                                 # one ReachMap per named set ("bubble" = result.reach)
    result.workspace("belt").top_down.only(elbow="up").sample_pairs(100, rng)
    more = result.with_points(points.lattice("belt_fine", belt, step=0.010))   # a NEW result; this one is untouched

A `PositionSet` is named positions (P, 3), nothing else. An analysis takes position sets and ONE `OrientationSet` and
evaluates every orientation at every position (Zach, 2026-12-06: "you cannot add a pose with its own orientation —
just sets of points, all evaluated with the same orientations. 90% of the time it's a single point set"). A region is
not data: it is a generator (`lattice`) that makes a lattice at its own step. The bubble is the same kind of generator
(FK cloud -> fitted shape -> lattice).

WHY the type is named for what it holds (Zach, 2026-12-06: "the type name tells you what it is; the backend is free to
change; the semantic layer matters"): `PositionSet` (was `PointSet`, kept one release as a deprecated alias) and
`OrientationSet` are the two inputs; a pose is their product, made inside the analysis, never an input.

WHY no per-set orientations (2026-12-06, removed the same day they landed: `points.pose`, `points.poses`,
`from_interests(as_pose=True)`): levels and scores compare across sets only when every set was asked the same
orientations. A different orientation set is a different analysis: `reach.analyze(arm, orientations=...)`.

WHY named sets kept apart (docs/proposals/point-sets-2026-12-06.md, option B): show/hide and per-set numbers need the
names. Sets are saved as `sets/<name>.reach.npz` next to the bubble's `reach.reach.npz`, each an ordinary reach map file.

Named things are read from where they already live (duck-typed, never imported): robot_msgs `NamedPose`
(`from_named_poses`: its tool position), and a description's `PointOfInterest` / `RegionOfInterest` (`from_interests`).
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .generators import frames as _frames
from .generators import points as _points
from .sampling import Box, GridShape, fit_grid, fk_cloud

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
class PositionSet:
    """Named positions (P, 3) in the arm's base frame, m: one of an analysis' two inputs (the other is its ONE
    `OrientationSet`). Knows nothing about what made it: `source` records it (provenance only, never read to solve)."""

    name: str
    positions: np.ndarray
    source: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_name(self.name)
        positions = np.asarray(self.positions, float).reshape(-1, 3)
        if not len(positions) or not np.all(np.isfinite(positions)):
            raise ValueError(f"position set {self.name!r}: positions must be finite and not empty")
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "source", dict(self.source))

    @property
    def kind(self) -> str:
        """"points" for every set made today. "pose" only for a set READ from a file saved before 2026-12-06 that
        carried its own single orientation (its saved `ReachMap` keeps that orientation; read-only legacy)."""
        return "pose" if self.source.get("generator") == "pose" else "points"

    @property
    def step_xyz(self) -> tuple[float, float, float] | None:
        """The lattice step per axis (m) when a generator recorded one."""
        value = self.source.get("step_m")
        if value is None:
            return None
        return tuple(float(v) for v in np.broadcast_to(np.asarray(value, float), (3,)))

    @property
    def step(self) -> float | None:
        """The lattice step (m, the smallest axis's) when a generator recorded one: the voxel size it is drawn at."""
        xyz = self.step_xyz
        return None if xyz is None else min(xyz)

    def __len__(self) -> int:
        return len(self.positions)

    def __repr__(self) -> str:
        step = f" @ {self.step * 1000:.0f} mm" if self.step else ""
        return f"PositionSet({self.name!r}, {len(self)} points{step}, {self.source.get('generator', '?')})"


# ================================================================================ generators: anything -> PointSet
def grid_for_cloud(cloud_points: np.ndarray, *, step=None, steps_across: int | None = None,
                   grid_shape="auto", box: Box | None = None) -> dict:
    """The bubble's grid from an FK cloud: the bounding-box lattice kept inside the tightest of box / sphere /
    cylinder / hull, padded one step (`sampling.fit_grid`). `step` (m, one number or one per axis) defaults to the
    longest side / `steps_across` (18 in 3-D, 40 on a plane). `grid_shape` may be a generator
    `(cloud_points (N, 3), step (3,)) -> (P, 3)`: its positions are the grid, kind "custom".
    Returns positions plus everything `analyze()` records in `config["settings"]`; "step" is the smallest axis's,
    "step_xyz" all three."""
    bbox = Box.around(cloud_points) if box is None else box
    extent = float(np.max(bbox.size))
    grid_dims = 3 - int(np.sum(np.asarray(bbox.size) == 0))
    if step is None:
        step = extent / (steps_across or (40 if grid_dims <= 2 else 18))
    step_xyz = np.broadcast_to(np.asarray(step, float), (3,)).copy()
    grid_step = float(step_xyz[0]) if np.all(step_xyz == step_xyz[0]) else step_xyz  # a scalar keeps today's numbers
    lattice = [int(len(np.unique(np.round(bbox.grid(grid_step)[:, a], 9)))) for a in range(3)]
    if callable(grid_shape):
        positions = np.asarray(grid_shape(np.asarray(cloud_points, float), step_xyz.copy()), float).reshape(-1, 3)
        name = f"{getattr(grid_shape, '__module__', '?')}:{getattr(grid_shape, '__qualname__', '?')}"
        shape, shape_counts = GridShape("custom", tuple(float(v) for v in bbox.center), box=bbox), {"custom": len(positions)}
        shape = _Custom(shape, name)
        auto = False
    else:
        shapes = GRID_SHAPES if grid_shape == "auto" else (grid_shape,)
        positions, shape, shape_counts = fit_grid(cloud_points, grid_step, shapes=shapes, box=box)
        auto = grid_shape == "auto" and box is None
    return {"positions": positions, "step": float(step_xyz.min()), "step_xyz": [float(v) for v in step_xyz], "shape": shape,
            "shape_counts": shape_counts, "lattice": lattice, "bbox": bbox, "grid_dims": grid_dims, "auto": auto}


@dataclass(frozen=True)
class _Custom:
    """A user generator's grid as a `GridShape`-like record (kind "custom", its import name)."""

    shape: GridShape
    generator: str

    @property
    def kind(self) -> str:
        return "custom"

    def describe(self) -> str:
        return f"custom ({self.generator})"

    def to_json(self) -> dict:
        return {"kind": "custom", "generator": self.generator, "center": list(self.shape.center)}

    def contains(self, p, tol: float = 1e-9):
        return self.shape.contains(p, tol)


def bubble(arm, *, step=None, steps_across: int | None = None, grid_shape="auto", box: Box | None = None,
           n_fk: int = 20_000, seed: int = 0) -> PositionSet:
    """The default analysis as a generator: FK cloud -> tightest fitted shape -> lattice, exactly the grid
    `analyze()` builds (same arguments, same numbers). All you set is the resolution (Zach, 2026-11-23: "the entire
    point is to do a full workspace analysis"); custom shapes are other sets.

    Passed to `analyze(points=[bubble(arm, steps_across=24), ...])` it IS the bubble's grid."""
    grid = grid_for_cloud(fk_cloud(arm, n_fk, seed=seed).points, step=step, steps_across=steps_across, grid_shape=grid_shape, box=box)
    return PositionSet(BUBBLE, grid["positions"], _bubble_source(grid, n_fk=n_fk, seed=seed))


def _bubble_source(grid: dict, *, n_fk: int, seed: int) -> dict:
    shape = grid["shape"]
    xyz = grid.get("step_xyz")
    step = grid["step"] if xyz is None or len(set(xyz)) == 1 else xyz
    return {"generator": "bubble", "step_m": step, "grid_shape": shape.kind, "grid_shape_text": shape.describe(),
            "grid_shape_auto": grid["auto"], "grid_shape_points": grid["shape_counts"], "lattice": grid["lattice"],
            "box": {"center": [float(v) for v in grid["bbox"].center], "size": [float(v) for v in grid["bbox"].size]},
            "grid_shape_json": shape.to_json(), "n_fk": n_fk, "seed": seed}


def lattice(name: str, box, step, *, pose=None) -> PositionSet:
    """A region: a box re-sampled at its own `step` (m, one number or one per axis), a dense re-analysis, never a
    lookup in the coarse bubble.

    `box` is anything with `center` and `size` (a `reach.Box`). With `pose` (4x4), the box's centre and size are in
    the pose's frame (a yawed belt, a tilted table): one box type with a pose, like a description's RegionOfInterest."""
    center = tuple(float(v) for v in box.center)
    size = tuple(float(v) for v in box.size)
    if pose is None:
        positions = Box(center, size).grid(step)
    else:
        positions = _points.posed(_points.box_lattice(size, step, center), np.asarray(pose, float))
    xyz = np.broadcast_to(np.asarray(step, float), (3,))
    source = {"generator": "lattice", "box": {"center": list(center), "size": list(size)},
              "step_m": float(xyz[0]) if np.all(xyz == xyz[0]) else [float(v) for v in xyz]}
    if pose is not None:
        source["pose"] = np.asarray(pose, float).round(9).tolist()
    return PositionSet(name, positions, source)


def point(name: str, xyz) -> PositionSet:
    """One position (3,), or several (N, 3), each asked every orientation of the analysis' set (fair levels)."""
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    return PositionSet(name, xyz, {"generator": "point", "xyz": xyz.round(9).tolist() if len(xyz) > 1 else xyz[0].round(9).tolist()})


def from_named_poses(named_poses, arm, *, prefix: str = "named") -> list[PositionSet]:
    """robot_msgs `NamedPose`s (duck-typed) -> one position set each, `prefix/<name>`: the tool POSITION of a
    Cartesian one (`tool_pose`), or of FK at a joint one's joints (matched to the arm by name). It is asked every
    orientation of the analysis' set like any other position; the pose's own orientation is kept in `source`
    ("tool_pose", provenance only): a pose is never an input with its own orientation (2026-12-06)."""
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
        made = point(f"{prefix}/{named.name}", T[:3, 3])
        out.append(PositionSet(made.name, made.positions, {**made.source, **source, "tool_pose": np.asarray(T, float).round(9).tolist()}))
    return out


def from_interests(description, base_from_parent, *, step=0.025) -> list[PositionSet]:
    """A description's interests (duck-typed: `.interests` or the iterable itself) -> sets in the arm's base frame.

    - a point of interest (`xyz`, `rpy`, `radius`) -> `point(name, xyz)` (its rpy places the frame; a POI is drawn
      as a sphere and asked every orientation of the analysis' set);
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
        else:
            made = point(interest.name, in_base[:3, 3])
        out.append(PositionSet(made.name, made.positions, {**made.source, **provenance}))
    return out


def flatten(sets) -> list[PositionSet]:
    """PositionSets, or lists of them (what `from_named_poses` / `from_interests` return), in order; duplicate names
    refused."""
    out = []
    for item in ([sets] if isinstance(sets, PositionSet) else sets):
        out.extend(flatten(item) if not isinstance(item, PositionSet) else [item])
    names = [s.name for s in out]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"point set names must be unique, repeated: {dupes}")
    return out


__all__ = ["BUBBLE", "PositionSet", "bubble", "check_name", "flatten", "from_interests", "from_named_poses", "grid_for_cloud",
           "lattice", "point"]

_REMOVED = {
    "pose": "points.pose was removed on 2026-12-06: an analysis asks ONE orientation set at every position. Use "
            "points.point(name, T[:3, 3]) and put the orientation in `reach.analyze(arm, orientations=...)`",
    "poses": "points.poses was removed on 2026-12-06: an analysis asks ONE orientation set at every position. Use "
             "points.point(name, Ts[:, :3, 3]) and put the orientations in `reach.analyze(arm, orientations=...)`",
}


def __getattr__(name: str):
    if name == "PointSet":
        warnings.warn("robot_reach.points.PointSet is now PositionSet (2026-12-06); the alias goes after one release",
                      DeprecationWarning, stacklevel=2)
        return PositionSet
    if name in _REMOVED:
        raise AttributeError(_REMOVED[name])
    raise AttributeError(f"module 'robot_reach.points' has no attribute {name!r}")
