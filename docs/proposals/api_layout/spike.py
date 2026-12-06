"""Spike (proposal only, no src/ edits): the generators lifted into a pure, numpy-only package, proved against
today's robot_reach, graspnetAPI's formulas and the real engine.

    taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach python /home/bam/robot_reach/docs/proposals/api_layout/spike.py

Proposal: docs/proposals/api-layout-2026-12-06.md. What each section proves:

1. purity      the package passes its own contract; today's sampling.py does not (it imports Arm); the check
               goes red when a violation is planted (mutation test: a ruler that can fail).
2. same answer every generator gives the same numbers as the robot_reach code it would replace (bit for bit).
3. graspnet    graspnet's `generate_views` and `viewpoint_params_to_matrix` are two arguments of the same
               functions, not a second copy.
4. safety      bam grasping's `_plane_basis` rule divides by zero for one normal; `frames.plane_basis` never does.
5. any set     tilt and roll read back from rotations alone, so ANY generator's set gets robot_reach's levels.
6. engine      generators -> OrientationSet -> rr.reach_map on the closed-form UR5e: the typed boundary works today.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import purity  # noqa: E402
from robot_generators import frames, orientations, points  # noqa: E402

import robot_reach as rr  # noqa: E402
from robot_reach import placement, sampling, viewer  # noqa: E402
from robot_reach.ready import tool_down  # noqa: E402
from robot_reach.robots import rr as rr_arm  # noqa: E402
from robot_reach.robots import shoulder3, ur5e  # noqa: E402


def same(a, b) -> str:
    """'identical' when bit-for-bit equal, else the largest difference."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return f"SHAPE {a.shape} vs {b.shape}"
    if np.array_equal(a, b):
        return "identical"
    worst = float(np.max(np.abs(a - b)))
    # WHY 1e-12: a different but equivalent operation order (graspnet's dot vs our matmul) moves the last bits only
    return f"equal to rounding ({worst:.0e})" if worst < 1e-12 else f"DIFFERS: max |diff| {worst:.1e}"


# ===================================================================================== 1. purity
def check_purity() -> dict:
    package = HERE / "robot_generators"
    result = {"spike": purity.violations(package)}
    with tempfile.TemporaryDirectory() as scratch:
        today = Path(scratch) / "today_generators"
        today.mkdir()
        for name in ("orientations", "sampling", "blobs"):
            shutil.copy(Path(sampling.__file__).with_name(f"{name}.py"), today / f"{name}.py")
        result["today"] = purity.violations(today)
        mutant = Path(scratch) / "robot_generators"
        shutil.copytree(package, mutant)
        planted = mutant / "points.py"
        planted.write_text(planted.read_text().replace(
            "import numpy as np\n", "import json\nimport numpy as np\n", 1).replace(
            "    pose = np.asarray(pose, float)\n", "    print('posing')\n    points[0] = 0.0\n    pose = np.asarray(pose, float)\n", 1))
        result["mutant"] = purity.violations(mutant)
    return result


# ===================================================================================== 2. same answer as today
def check_same_as_today() -> list[tuple[str, str]]:
    rows = []
    for approach, tilt_step, n_rolls, max_tilt in [((0, 0, -1), 45.0, 6, 180.0), ((1.0, 1.0, -1.0), 30.0, 8, 120.0),
                                                   ((1, 0, 0), 15.0, 12, 90.0)]:
        today = rr.OrientationSet.sample(approach=approach, tilt_step_deg=tilt_step, n_rolls=n_rolls, max_tilt_deg=max_tilt)
        rings = orientations.tilt_rings(approach, tilt_step, max_tilt)
        rotations = frames.frames_from_axis(rings.directions, orientations.rolls(n_rolls))
        label = f"OrientationSet.sample(approach={approach}, {tilt_step:g}° rings to {max_tilt:g}°, {n_rolls} rolls) [{len(today)}]"
        rows.append((label + " .R", same(today.R, rotations)))
        rows.append((label + " .tilt", same(today.tilt, np.repeat(rings.tilt, n_rolls))))
    for center, size, step in [((0.5, 0, 0.2), (0.4, 0.6, 0.2), 0.05), ((0, 0, 0), (0.33, 0.0, 0.1), 0.04)]:
        rows.append((f"Box({center}, {size}).grid({step})", same(sampling.Box(center, size).grid(step), points.box_lattice(size, step, center))))
    for arm in (ur5e(), shoulder3(), rr_arm()):
        cloud = sampling.fk_cloud(arm, 20_000).points
        step = float(np.max(np.ptp(cloud, axis=0))) / 18
        today_positions, today_shape, today_counts = sampling.fit_grid(cloud, step)
        positions, shape, counts = points.fit_lattice(cloud, step)
        rows.append((f"fit_grid({arm.name} FK cloud, {step * 1000:.0f} mm) -> {today_shape.kind}, {len(today_positions):,} pts",
                     same(today_positions, positions) + ("" if (shape.kind, counts) == (today_shape.kind, today_counts) else " (SHAPE DIFFERS)")))
    rows.append(("sampling._sphere_directions(98)", same(sampling._sphere_directions(98), orientations.fibonacci_directions(98))))
    rows.append(("placement._sphere_directions(64)", same(placement._sphere_directions(64), orientations.fibonacci_directions(64))))
    rpy = (10.0, -20.0, 35.0)
    box_pose = frames.pose(viewer.rpy_matrix(rpy), (0.5, 0.1, 0.2))
    rows.append(("viewer.box_positions(Ask-here box)", same(viewer.box_positions((0.5, 0.1, 0.2), (0.3, 0.2, 0.1), rpy, 0.05),
                                                           points.posed(points.box_lattice((0.3, 0.2, 0.1), 0.05), box_pose))))
    from robot_msgs.geometry.rotations import euler_to_matrix

    rows.append(("viewer.rpy_matrix == robot_msgs euler_to_matrix", same(viewer.rpy_matrix(rpy), euler_to_matrix(*np.deg2rad(rpy)))))
    rows.append(("placement.rpy_matrices == robot_msgs euler_to_matrix",
                 same(placement.rpy_matrices(np.deg2rad([rpy, (0, 0, 90)])), euler_to_matrix(*np.deg2rad([rpy, (0, 0, 90)]).T))))
    grid = points.box_lattice((0.4, 0.6, 0.0), 0.1, (0.5, 0.0, 0.1))
    for yaw in (0.0, 90.0, 37.0):
        down = frames.frames_from_axis([(0, 0, -1)], [-np.deg2rad(yaw)])
        rows.append((f"ready.tool_down(yaw {yaw:g}°) == one ring, roll -yaw", same(tool_down(grid, yaw)[:, :3, :3], np.repeat(down, len(grid), 0))))
    return rows


# ===================================================================================== 3. graspnet
def graspnet_generate_views(n, phi=(np.sqrt(5) - 1) / 2, center=np.zeros(3, dtype=np.float32), radius=1):
    """ORACLE, transcribed from graspnetAPI/utils/utils.py `generate_views` (github.com/graspnet/graspnetAPI)."""
    idxs = np.arange(n, dtype=np.float32)
    z_coords = (2 * idxs + 1) / n - 1
    x_coords = np.sqrt(1 - z_coords**2) * np.cos(2 * idxs * np.pi * phi)
    y_coords = np.sqrt(1 - z_coords**2) * np.sin(2 * idxs * np.pi * phi)
    views = np.stack([x_coords, y_coords, z_coords], axis=1)
    return radius * np.array(views) + center


def graspnet_viewpoint_params_to_matrix(towards, angle):
    """ORACLE, transcribed from graspnetAPI/utils/utils.py `viewpoint_params_to_matrix`."""
    axis_x = towards
    axis_y = np.array([-axis_x[1], axis_x[0], 0])
    if np.linalg.norm(axis_y) == 0:
        axis_y = np.array([0, 1, 0])
    axis_x = axis_x / np.linalg.norm(axis_x)
    axis_y = axis_y / np.linalg.norm(axis_y)
    axis_z = np.cross(axis_x, axis_y)
    turn = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    frame = np.c_[axis_x, np.c_[axis_y, axis_z]]
    return frame.dot(turn)


def check_graspnet() -> list[tuple[str, str]]:
    rows = [("generate_views(300)", same(graspnet_generate_views(300), orientations.fibonacci_directions(300, "graspnet"))),
            ("generate_views(300, center, R=0.2)", same(graspnet_generate_views(300, center=np.array([0.1, 0.2, 0.3]), radius=0.2),
                                                        points.sphere_surface(300, 0.2, (0.1, 0.2, 0.3), "graspnet")))]
    views = graspnet_generate_views(300)
    angles = np.arange(12) * np.pi / 12
    oracle = np.stack([graspnet_viewpoint_params_to_matrix(-view, angle) for view in views for angle in angles])
    rows.append(("300 views x 12 angles: viewpoint_params_to_matrix(-view, angle)", same(oracle, orientations.view_rotations(300, 12))))
    rng = np.random.default_rng(0)
    towards = np.vstack([rng.normal(size=(2000, 3)), [[0, 0, 1], [0, 0, -1], [1, 0, 0]]])
    turns = rng.uniform(-np.pi, np.pi, len(towards))
    oracle = np.stack([graspnet_viewpoint_params_to_matrix(t, a) for t, a in zip(towards, turns)])
    ours = np.concatenate([frames.frames_from_axis(t[None], [a], approach_column=0, side="world_z_cross") for t, a in zip(towards, turns)])
    rows.append(("2,003 random towards (incl. vertical) x angle", same(oracle, ours)))
    return rows


# ===================================================================================== 4. plane basis
def check_plane_basis() -> list[tuple[str, str]]:
    def grasping_rule(normal):  # bam grasping proposals.py `_plane_basis`, re-derived from its docstring: u = n x camera y
        u = np.cross(normal, [0.0, 1.0, 0.0])
        u = u / np.linalg.norm(u)
        return u, np.cross(normal, u)

    with np.errstate(invalid="ignore", divide="ignore"):
        u, v = grasping_rule(np.array([0.0, 1.0, 0.0]))
    rows = [("grasping rule, normal = camera +y", f"u = {np.round(u, 3)} (NaN: divides by |n x y| = 0)")]
    rng = np.random.default_rng(1)
    normals = np.vstack([np.eye(3), -np.eye(3), rng.normal(size=(10_000, 3))])
    worst = 0.0
    for normal in normals:
        u, v = frames.plane_basis(normal)
        n = normal / np.linalg.norm(normal)
        worst = max(worst, abs(u @ v), abs(u @ n), abs(np.linalg.norm(u) - 1), np.linalg.norm(np.cross(u, v) - n))
    rows.append((f"frames.plane_basis, {len(normals):,} normals (6 axes + random)", f"finite, orthonormal, u x v = n to {worst:.1e}"))
    return rows


# ===================================================================================== 5. tilt and roll from rotations
def check_tilt_roll() -> list[tuple[str, str]]:
    rows = []
    for approach in ((0, 0, -1), (1.0, 1.0, -1.0)):
        today = rr.OrientationSet.sample(approach=approach)
        tilt, roll = orientations.tilt_and_roll(today.R, today.approach)
        rows.append((f"OrientationSet.sample(approach={approach}): tilt from R alone", same(np.round(tilt, 9), np.round(today.tilt, 9))))
        turn = np.angle(np.exp(1j * (roll - today.roll)))  # roll difference wrapped into (-pi, pi]
        rows.append((f"OrientationSet.sample(approach={approach}): roll from R alone (wrapped)", same(np.round(turn, 9) + 0.0, np.zeros(len(turn)))))
    return rows


# ===================================================================================== 6. engine
def orientation_set(rotations, approach=(0.0, 0.0, -1.0)) -> rr.OrientationSet:
    """The typed boundary (proposal P5): any generator's rotations -> robot_reach's OrientationSet."""
    tilt, roll = orientations.tilt_and_roll(rotations, approach)
    tilt = np.where(tilt < 1e-9, 0.0, tilt)
    return rr.OrientationSet(R=np.asarray(rotations, float), tilt=tilt, roll=roll, approach=frames.unit(np.asarray(approach, float)))


def check_engine() -> list[tuple[str, str]]:
    arm = ur5e()
    belt_pose = frames.pose(frames.rotations_about_axis(2, np.deg2rad(30.0)), (0.45, 0.10, 0.05))
    belt = points.posed(points.box_lattice((0.40, 0.60, 0.0), 0.05), belt_pose)  # a yawed belt: one layer at its top
    sets = {
        "tilt rings 45° to 180° x 6 rolls (today's default)": frames.frames_from_axis(orientations.tilt_rings().directions, orientations.rolls(6)),
        "graspnet: 64 Fibonacci views x 6 rolls (no exact down)": frames.frames_from_axis(-orientations.fibonacci_directions(64, "graspnet"), orientations.rolls(6)),
        "the same + the exact approach as ring 0": frames.frames_from_axis(
            np.vstack([[0.0, 0.0, -1.0], -orientations.fibonacci_directions(64, "graspnet")]), orientations.rolls(6)),
    }
    rows = []
    for label, rotations in sets.items():
        start = time.perf_counter()
        oriented = orientation_set(rotations)
        reach = rr.reach_map(arm, belt, oriented)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an empty top-down subset: mean of nothing
            levels = reach.levels()
            top_down_tested = int(oriented.four_dof.sum())
            top_down_true = int(reach.workspace("four_dof").sum())
        share = {name: f"{np.mean(levels >= key):.0%}" for key, name in ((3, "reachable"), (4, "top-down"), (5, "hemisphere"), (6, "dexterous"))}
        claim = (f"top-down orientations tested: {top_down_tested}; top-down mask true at {top_down_true} pts; "
                 f"levels() >= top-down at {int(np.sum(levels >= 4))} pts")
        if top_down_tested == 0 and np.any(levels >= 4):
            claim += "  <- OVER-CLAIM: nesting promotes hemisphere points to 'top-down' with no top-down orientation tested"
        rows.append((f"{label}: {len(belt)} belt pts x {len(rotations)} orientations",
                     f"{share} · {reach.code_counts()} · {time.perf_counter() - start:.1f} s"))
        rows.append(("      ", claim))
    return rows


def main() -> int:
    print("robot_generators spike: pure numpy point/orientation generators, checked against today's robot_reach\n")
    result = check_purity()
    print("1. purity (docs/proposals/api_layout/purity.py)")
    print(f"   robot_generators/          : {'pure, 0 violations' if not result['spike'] else result['spike']}")
    print(f"   today's orientations/sampling/blobs: {len(result['today'])} violation(s): {'; '.join(result['today'])}")
    print(f"   mutant (json + print + write into an argument planted): {len(result['mutant'])} violation(s), the check goes red:")
    for line in result["mutant"]:
        print(f"      {line}")
    sections = [("2. same answer as today's robot_reach", check_same_as_today), ("3. graspnetAPI (oracle: its formulas transcribed)", check_graspnet),
                ("4. plane basis (bam grasping)", check_plane_basis), ("5. tilt and roll from rotations alone", check_tilt_roll),
                ("6. generators -> OrientationSet -> rr.reach_map, closed-form UR5e, a belt yawed 30°", check_engine)]
    failed = bool(result["spike"]) or not result["mutant"]
    for title, check in sections:
        print(f"\n{title}")
        for label, verdict in check():
            print(f"   {label:<92} {verdict}")
            failed |= verdict.startswith("SHAPE") or "DIFFERS" in verdict
    print("\nverdict:", "FAIL" if failed else "every generator matches; the package is pure; the engine takes its output unchanged")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
