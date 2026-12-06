"""Named point sets on the real API (landed 2026-12-06; was the proposal's prototype): generators make points, one
analysis checks them all.

    taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach python /home/bam/robot_reach/docs/proposals/point_sets.py

Proposal: docs/proposals/point-sets-2026-12-06.md (option B, accepted). Zach's ask (Daily Note - Dec 6 2026, "Whats
next here"): "split into the generators and the points. add_points(name, points...) it shouldn't care actually what
produces the points!" and "it's not either or": the coarse bubble AND a dense re-analysis inside a region.

What this run shows, on the closed-form UR5e:

1. `reach.analyze(arm, points=[...])`: the bubble (FK cloud -> fitted shape -> lattice) plus a dense 25 mm belt
   lattice, a drop point and exact poses, all through the one engine (`checked_inverse`: limits, FK round trip,
   duplicates, collision, torque, singularity) with the ONE shared orientation set.
2. A pose is a tiny analysis with its own single orientation: all 8 IK configurations, or the reason it fails.
3. Coarse vs dense on the belt: where the bubble's nearest-voxel answer and the dense re-analysis disagree.
4. `result.workspace("belt")` is the downstream `ReachableWorkspace`, unchanged.
5. `result.with_points(...)` returns a new result; `result.save` writes `sets/<name>.reach.npz`.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import robot_reach as reach
from robot_reach import points
from robot_reach.robots import ur5e

OUT = Path("/home/bam/robot_reach/out/point_sets_ur5e")


def top_down_pose(xyz, yaw_deg: float = 0.0) -> np.ndarray:
    """The tool's +Z straight down, its x along `yaw_deg`."""
    yaw = np.radians(yaw_deg)
    tool = np.eye(4)
    tool[:3, :3] = [[np.cos(yaw), np.sin(yaw), 0.0], [np.sin(yaw), -np.cos(yaw), 0.0], [0.0, 0.0, -1.0]]
    tool[:3, 3] = xyz
    return tool


def tilted_pose(xyz, tilt_deg: float) -> np.ndarray:
    """Straight down, then tilted about the base y axis by `tilt_deg`."""
    t = np.radians(tilt_deg)
    tilt = np.array([[np.cos(t), 0.0, np.sin(t)], [0.0, 1.0, 0.0], [-np.sin(t), 0.0, np.cos(t)]])
    tool = top_down_pose(xyz)
    tool[:3, :3] = tilt @ tool[:3, :3]
    return tool


def main() -> None:
    arm = ur5e()
    belt = reach.Box(center=(0.70, 0.0, 0.0), size=(0.4, 0.8, 0.2))  # at the edge of reach: where coarse vs dense matters

    start = time.perf_counter()
    result = reach.analyze(arm, points=[
        points.lattice("belt", belt, step=0.025),                       # a region: re-analysed densely, not looked up
        points.point("drop_bin", (0.30, -0.45, 0.30)),                  # a point: every shared orientation
        points.pose("pick_center", top_down_pose((0.5, 0.0, 0.15))),    # exact poses: only their own orientation
        points.pose("camera_peek", tilted_pose((0.35, 0.30, 0.45), 35.0)),
        points.pose("too_far", top_down_pose((1.10, 0.0, 0.10))),
    ])
    print(f"UR5e (closed form), shared orientation set: {result.reach.orientations.describe()}")
    print(f"reach.analyze(arm, points=[...]) in {time.perf_counter() - start:.1f} s: {list(result.points)}\n")

    for name in ("bubble", "belt", "drop_bin"):
        s = result.set_summary(name)
        step = result.point_set(name).step
        print(f"[{name}] {s['points']:,} points{f' @ {step * 1000:.0f} mm' if step else ''} × {s['orientations']} orientations "
              f"= {s['targets']:,} targets, {s['seconds']:.2f} s")
        print(f"    share of points at least: {s['share_at_least']}")
    for name in ("pick_center", "camera_peek", "too_far"):
        s = result.set_summary(name)
        verdict = "REACHABLE" if s["reachable"] else "NOT reachable"
        configurations = f" · {', '.join(s['configurations'])}" if s.get("configurations") else ""
        print(f"[{name}] {verdict}: {s['ik_solutions']} IK solutions · codes {s['codes']}{configurations}")

    # Not either/or: what the coarse bubble SAYS about the belt vs what the dense analysis FINDS there.
    belt_points = result.point_set("belt").positions
    coarse_says = result.workspace().top_down.contains(belt_points)
    dense_finds = result.points["belt"].levels() >= 4
    disagree = coarse_says != dense_finds
    print("\nbelt, top-down at every yaw: coarse bubble (nearest voxel) vs dense re-analysis:")
    print(f"    coarse voxel {result.config['step'] * 1000:.0f} mm says {coarse_says.mean():.1%} of the belt's {len(belt_points):,} points; "
          f"dense 25 mm analysis finds {dense_finds.mean():.1%}")
    print(f"    they disagree on {int(disagree.sum())} of the belt's points ({disagree.mean():.1%}): "
          f"{int((disagree & ~dense_finds).sum())} the bubble over-claims, {int((disagree & dense_finds).sum())} it misses")

    # Any set is the downstream API, unchanged.
    pairs = result.workspace("belt").top_down.only(elbow="up").sample_pairs(3, np.random.default_rng(0))
    print(f"\nresult.workspace('belt').top_down.only(elbow='up').sample_pairs(3) -> pose {pairs.pose.shape}, q {pairs.q.shape}")
    print(f"    first pair's IK configuration: {pairs.configuration_name(0, 0)}")

    # A new result, the old one untouched.
    more = result.with_points(points.point("drop_bin_2", (0.30, 0.45, 0.30)))
    print(f"\nresult.with_points(point('drop_bin_2', ...)): {list(more.points)}; the original still has {len(result.points)} sets")

    folder = result.save(OUT)
    files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    print(f"\nsaved {folder}: {files}")
    again = reach.load(folder)
    print(f"reach.load -> {list(again.points)}; belt codes identical: {np.array_equal(again.points['belt'].code, result.points['belt'].code)}")


if __name__ == "__main__":
    main()
