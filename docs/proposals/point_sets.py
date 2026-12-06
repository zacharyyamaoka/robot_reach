"""Proposal (prototype, not src/): named point sets — generators make points, one analysis checks them all.

    taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach python /home/bam/robot_reach/docs/proposals/point_sets.py

Proposal text: docs/proposals/point-sets-2026-12-06.md. Zach's ask (Daily Note - Dec 6 2026, "Whats next here"):
"split into the generators and the points. add_points(name, points...) it shouldn't care actually what produces
the points!" — and "it's not either or": the coarse bubble AND a dense re-analysis inside a region.

What this file proves runs TODAY, on main's robot_reach, without touching src/:

1. The bubble is just one generator (`bubble`: FK cloud -> fitted shape -> lattice), the same steps
   `analyze()` runs.
2. A region is a generator (`lattice`: a box at its own, finer step), not data: it re-runs the reach analysis
   inside the box, it does not sample the coarse map.
3. A point gets every orientation of the shared set (fair comparison); a pose gets exactly its own one.
4. Every set is solved by the one engine, `rr.reach_map` — the same re-checks, every IK solution, the same codes,
   IK configurations and workspace levels as the bubble — and saved as an ordinary `*.reach.npz` per set, so
   `ReachableWorkspace.from_reach_map` (regions, `inside`, `only`, `sample_pairs`) works on any set unchanged.

The only thing this prototype adds is a name, a source record and a folder layout. That is the point: the
engine already is `add_points`; what is missing is keeping its answers named, saved and switchable.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import robot_reach as rr
from robot_reach.codes import LEVEL_NAMES, Code
from robot_reach.orientations import OrientationSet
from robot_reach.robots import ur5e
from robot_reach.sampling import fit_grid, fk_cloud
from robot_reach.workspace import ReachableWorkspace

SCHEMA = "robot_reach.point_sets.v0-proposal"


# ================================================================================ the data: a point set
@dataclass(frozen=True, eq=False)
class PointSet:
    """Named positions x one orientation set. Knows nothing about what produced it (`source` only records it).

    `orientations=None` means "the shared set" (the bubble's), so levels compare across sets.
    A pose is a PointSet with one position and a one-orientation set."""

    name: str
    positions: np.ndarray  # (P, 3) in the arm base frame, m
    orientations: OrientationSet | None = None  # None = the shared set
    source: dict = field(default_factory=dict)  # {"generator": ..., its arguments} — provenance, never read to solve


# ================================================================================ generators: anything -> PointSet
def bubble(arm: rr.Arm, *, steps_across: int = 18, n_fk: int = 20_000, seed: int = 0) -> PointSet:
    """The default analysis as a generator: FK cloud -> tightest fitted shape -> lattice (what analyze() does)."""
    cloud = fk_cloud(arm, n_fk, seed=seed)
    extent = float(np.max(np.ptp(cloud.points, axis=0)))
    step = extent / steps_across
    positions, shape, _ = fit_grid(cloud.points, step)
    return PointSet("bubble", positions, None, {"generator": "bubble", "step_m": step, "shape": shape.describe(), "n_fk": n_fk})


def lattice(name: str, box: rr.Box, step: float, orientations: OrientationSet | None = None) -> PointSet:
    """A region: a box re-sampled at its own step (a dense re-analysis, not a lookup in the coarse map)."""
    return PointSet(name, box.grid(step), orientations,
                    {"generator": "lattice", "box": {"center": list(box.center), "size": list(box.size)}, "step_m": step})


def point(name: str, xyz) -> PointSet:
    """One position, every orientation of the shared set."""
    return PointSet(name, np.asarray(xyz, float).reshape(1, 3), None, {"generator": "point", "xyz": list(xyz)})


def pose(name: str, tool_pose: np.ndarray, approach=(0.0, 0.0, -1.0)) -> PointSet:
    """One exact tool pose (4x4): its position and ONLY its orientation."""
    rotation = np.asarray(tool_pose, float)[:3, :3]
    approach = np.asarray(approach, float)
    tilt = float(np.arccos(np.clip(rotation[:, 2] @ approach, -1.0, 1.0)))
    one = OrientationSet(R=rotation[None], tilt=np.array([tilt]), roll=np.zeros(1), approach=approach)
    return PointSet(name, np.asarray(tool_pose, float)[:3, 3][None], one,
                    {"generator": "pose", "tool_pose": np.asarray(tool_pose, float).round(6).tolist()})


# ================================================================================ one analysis over every set
@dataclass(eq=False)
class PointSetResult:
    arm_name: str
    shared: OrientationSet
    sets: dict[str, PointSet]
    maps: dict[str, rr.ReachMap]  # one ReachMap per set: the same type the bubble has today

    def workspace(self, name: str) -> ReachableWorkspace:
        """Any set as the downstream API (regions, inside, only, sample_pairs) — unchanged code."""
        step = self.sets[name].source.get("step_m")
        return ReachableWorkspace.from_reach_map(self.maps[name], voxel_size=step)

    def summary(self, name: str) -> dict:
        m = self.maps[name]
        out = {"points": m.n_positions, "orientations": m.n_orientations, "targets": m.n_positions * m.n_orientations,
               "ok_solutions": int(len(m.sol_index)), "seconds": round(m.seconds, 2)}
        if m.n_orientations > 1:  # levels only mean something over an orientation SET
            levels = m.levels()
            out["share_at_least"] = {LEVEL_NAMES[k]: round(float(np.mean(levels >= k)), 3) for k in (3, 4, 5, 6)}
        return out

    def save(self, folder: str | Path) -> Path:
        folder = Path(folder)
        (folder / "sets").mkdir(parents=True, exist_ok=True)
        index = []
        for name, m in self.maps.items():
            m.save(folder / "sets" / name)
            index.append({"name": name, "source": self.sets[name].source,
                          "orientation": m.orientations.resolution(), "shared_orientations": self.sets[name].orientations is None,
                          "summary": self.summary(name)})
        (folder / "point_sets.json").write_text(json.dumps({"schema": SCHEMA, "arm": self.arm_name, "sets": index}, indent=1))
        return folder


def analyze_sets(arm: rr.Arm, sets: list[PointSet], shared: OrientationSet | None = None) -> PointSetResult:
    """Run the one engine on every set. A set without its own orientations gets the shared set."""
    shared = shared or OrientationSet.sample()
    maps = {}
    for point_set in sets:
        maps[point_set.name] = rr.reach_map(arm, point_set.positions, point_set.orientations or shared)
    return PointSetResult(arm.name, shared, {s.name: s for s in sets}, maps)


# ================================================================================ the run
def top_down_pose(xyz, yaw_deg: float = 0.0) -> np.ndarray:
    yaw = np.radians(yaw_deg)
    tool = np.eye(4)
    # tool +Z straight down, x along yaw
    tool[:3, :3] = np.array([[np.cos(yaw), np.sin(yaw), 0.0], [np.sin(yaw), -np.cos(yaw), 0.0], [0.0, 0.0, -1.0]])
    tool[:3, 3] = xyz
    return tool


def tilted_pose(xyz, tilt_deg: float) -> np.ndarray:
    """Straight down, then tilted about the base y axis by `tilt_deg`."""
    t = np.radians(tilt_deg)
    tilt = np.array([[np.cos(t), 0.0, np.sin(t)], [0.0, 1.0, 0.0], [-np.sin(t), 0.0, np.cos(t)]])
    tool = top_down_pose(xyz)
    tool[:3, :3] = tilt @ tool[:3, :3]
    return tool


def describe_pose(m: rr.ReachMap) -> str:
    ok = int(m.n_solutions[0, 0])
    codes = m.code_counts()
    configs = ""
    if m.sol_config is not None and len(m.sol_config):
        configs = " · " + ", ".join(m.configurations.name(int(c)) for c in m.sol_config)
    return f"{'REACHABLE' if ok else 'NOT reachable'}: {ok} IK solutions · codes {codes}{configs}"


def main() -> None:
    arm = ur5e()
    belt = rr.Box(center=(0.70, 0.0, 0.0), size=(0.4, 0.8, 0.2))  # a belt at the edge of reach: where coarse vs dense matters

    t0 = time.perf_counter()
    coarse = bubble(arm)
    sets = [
        coarse,                                                    # the default analysis: one generator among others
        lattice("belt", belt, step=0.025),                         # dense re-analysis inside the belt
        point("drop_bin", (0.30, -0.45, 0.30)),                    # a point: every shared orientation
        pose("pick_center", top_down_pose((0.5, 0.0, 0.15))),      # exact poses: only their own orientation
        pose("camera_peek", tilted_pose((0.35, 0.30, 0.45), 35.0)),
        pose("too_far", top_down_pose((1.10, 0.0, 0.10))),
    ]
    result = analyze_sets(arm, sets)
    print(f"UR5e (closed form), shared orientation set: {result.shared.describe()}")
    print(f"solved {len(sets)} sets in {time.perf_counter() - t0:.1f} s\n")

    for name in ("bubble", "belt", "drop_bin"):
        s = result.summary(name)
        step = result.sets[name].source.get("step_m")
        print(f"[{name}] {s['points']:,} points{f' @ {step * 1000:.0f} mm' if step else ''} × {s['orientations']} orientations "
              f"= {s['targets']:,} targets, {s['seconds']} s")
        print(f"    share of points at least: {s['share_at_least']}")
    for name in ("pick_center", "camera_peek", "too_far"):
        print(f"[{name}] {describe_pose(result.maps[name])}")

    # Not either/or: what the coarse bubble SAYS about the belt vs what the dense analysis FINDS there.
    belt_points = result.sets["belt"].positions
    coarse_ws = result.workspace("bubble")
    dense_levels = result.maps["belt"].levels()
    print("\nbelt, top-down at every yaw — coarse bubble (nearest voxel) vs dense re-analysis:")
    print(f"    coarse voxel {result.sets['bubble'].source['step_m'] * 1000:.0f} mm says {np.mean(coarse_ws.top_down.contains(belt_points)):.1%} "
          f"of the belt's {len(belt_points):,} points;  dense 25 mm analysis finds {np.mean(dense_levels >= 4):.1%}")
    disagree = coarse_ws.top_down.contains(belt_points) != (dense_levels >= 4)
    print(f"    they disagree on {int(disagree.sum())} of the belt's points ({disagree.mean():.1%}): "
          f"{int((disagree & ~(dense_levels >= 4)).sum())} the bubble over-claims, {int((disagree & (dense_levels >= 4)).sum())} it misses")

    # Any set is the downstream API, unchanged.
    belt_ws = result.workspace("belt")
    pairs = belt_ws.top_down.only(elbow="up").sample_pairs(3, np.random.default_rng(0))
    print(f"\nresult.workspace('belt').top_down.only(elbow='up').sample_pairs(3) -> pose {pairs.pose.shape}, q {pairs.q.shape}")
    print(f"    first pair's IK configuration: {pairs.configuration_name(0, 0)}")

    out = result.save(Path("/home/bam/robot_reach/out/point_sets_ur5e"))
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    print(f"\nsaved {out}: {files}")


if __name__ == "__main__":
    main()
