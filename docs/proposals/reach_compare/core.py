"""The shared core every comparison prototype reads: N saved results, each at a base pose in ONE world frame, judged
on ONE world lattice, one workspace level at a time (the levels switch in lock step).

    from core import Fleet
    fleet = Fleet.load(["ur3e", "ur5e", "ur10e"])            # out/reach_compare/<name>/, base poses at the origin
    fleet.pose["ur10e"] = (1.2, 0, 0, 0, 0, 0)               # x, y, z (m), roll, pitch, yaw (rad): the gizmo's value
    occ = fleet.occupancy("hemisphere")                      # {name: (N,) bool over fleet.lattice}

WHY no new analysis: per robot this is `placement.covered_mask(grid, world_points, base_pose, kind)` - the same
nearest-voxel lookup, judged against the world's down, that the placement view already uses for its box. A
comparison is that call N times over one shared lattice. Nothing is re-solved; every voxel is a checked IK answer.

Limit, stated: the lookup snaps each world point to the robot's nearest voxel, so a boundary can move by up to half a
step (here 37.5 mm) when the robot's lattice and the world lattice are out of phase. At the default pose (origin)
and an equal step the lattices share their phase only if the grids' origins line up; `phase_error()` reports it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import robot_reach as rr
from robot_reach.placement import ReachGrid, covered_mask

from arms import LABELS, LEVELS, OUT, STEP

DEFAULT_POSE = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass
class Fleet:
    names: list[str]
    grids: dict[str, ReachGrid]
    results: dict
    pose: dict[str, tuple] = field(default_factory=dict)
    step: float = STEP

    @classmethod
    def load(cls, names, folder=OUT, step: float = STEP) -> Fleet:
        results = {n: rr.load(folder / n, rebuild_arm=False) for n in names}
        # WHY from_reach_map without the arm: the belt-plane body check is placement's, not needed to compare reach
        grids = {n: ReachGrid.from_reach_map(r.reach, r.config["step"], n) for n, r in results.items()}
        return cls(list(names), grids, results, {n: DEFAULT_POSE for n in names}, step)

    def label(self, name: str) -> str:
        return LABELS.get(name, name)

    # ------------------------------------------------------------------ world frame
    def base_matrix(self, name: str) -> np.ndarray:
        from robot_reach.placement import pose_matrix

        return pose_matrix(self.pose[name])

    def world_points_of(self, name: str) -> np.ndarray:
        """The robot's own grid points, moved into the world by its base pose."""
        T = self.base_matrix(name)
        return self.grids[name].positions @ T[:3, :3].T + T[:3, 3]

    @property
    def lattice(self) -> np.ndarray:
        """(N, 3) the shared world lattice: multiples of `step`, covering every robot's grid at its pose."""
        pts = np.concatenate([self.world_points_of(n) for n in self.names])
        lo = np.floor(pts.min(0) / self.step) - 1
        hi = np.ceil(pts.max(0) / self.step) + 1
        axes = [np.arange(a, b + 1) * self.step for a, b in zip(lo, hi)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)

    def lattice_shape(self) -> tuple[np.ndarray, tuple[int, int, int]]:
        """(the lattice's lowest corner, its (nx, ny, nz)) so occupancy reshapes to a 3-D array (index 'ij')."""
        pts = np.concatenate([self.world_points_of(n) for n in self.names])
        lo = np.floor(pts.min(0) / self.step) - 1
        hi = np.ceil(pts.max(0) / self.step) + 1
        return lo * self.step, tuple(int(v) for v in (hi - lo + 1))

    def phase_error(self) -> dict[str, float]:
        """Per robot, how far (m) its own grid points sit from the shared lattice: 0 = the comparison is exact."""
        out = {}
        for n in self.names:
            p = self.world_points_of(n)
            out[n] = float(np.abs(p - np.round(p / self.step) * self.step).max())
        return out

    # ------------------------------------------------------------------ the one query
    def occupancy(self, level: str, points: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """{name: (N,) bool}: which world points each robot reaches at `level` (judged against the world's down)."""
        if level not in LEVELS:
            raise ValueError(f"level {level!r}; levels are {LEVELS}")
        pts = self.lattice if points is None else np.asarray(points, float)
        return {n: covered_mask(self.grids[n], pts, self.pose[n], level) for n in self.names}

    def volume_m3(self, level: str) -> dict[str, float]:
        """Per robot, the volume of its own voxels at `level` (counted on its own grid: no resampling)."""
        return {n: float(self.grids[n].mask(level).sum()) * self.grids[n].step ** 3 for n in self.names}
