"""Freeze today's generator outputs (robot_reach main @ ec659fe, before generators/ landed) as golden numbers.

    uv run --project /home/bam/robot_reach python /home/bam/robot_reach/tests/fixtures/golden/build_golden.py

WHY frozen once, never rebuilt: tests/test_generators.py checks that routing every caller through
`robot_reach.generators` changed no number. Rebuilding this file from the new code would make the ruler the thing it
measures. It also writes `result_v3_ur5e/`: a small result saved by the pre-point-sets code, so old results keep loading.

It runs only on that old commit (it imports `robot_reach.placement` and `robot_reach.ready`, which moved to
robot_placement / robot_ready_pose on 2026-12-06): a record of how the numbers were made, not a script to rerun.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

import robot_reach as rr
from robot_reach import placement, sampling, viewer
from robot_reach.ready import tool_down
from robot_reach.robots import rr as rr_arm
from robot_reach.robots import shoulder3, ur5e

HERE = Path(__file__).resolve().parent


def main() -> None:
    out = {}
    for i, (approach, tilt_step, n_rolls, max_tilt) in enumerate([((0, 0, -1), 45.0, 6, 180.0), ((1.0, 1.0, -1.0), 30.0, 8, 120.0),
                                                                  ((1, 0, 0), 15.0, 12, 90.0)]):
        s = rr.OrientationSet.sample(approach=approach, tilt_step_deg=tilt_step, n_rolls=n_rolls, max_tilt_deg=max_tilt)
        out[f"orient{i}_R"], out[f"orient{i}_tilt"], out[f"orient{i}_roll"] = s.R, s.tilt, s.roll
    out["box0"] = sampling.Box((0.5, 0, 0.2), (0.4, 0.6, 0.2)).grid(0.05)
    out["box1"] = sampling.Box((0, 0, 0), (0.33, 0.0, 0.1)).grid(0.04)
    for name, arm in (("ur5e", ur5e()), ("shoulder3", shoulder3()), ("rr", rr_arm())):
        cloud = sampling.fk_cloud(arm, 20_000).points
        step = float(np.max(np.ptp(cloud, axis=0))) / 18
        positions, shape, counts = sampling.fit_grid(cloud, step)
        out[f"fit_{name}"] = positions
        out[f"fit_{name}_kind"] = np.array(shape.kind)
    out["sphere98"] = sampling._sphere_directions(98)
    out["placement_sphere64"] = placement._sphere_directions(64)
    out["box_positions"] = viewer.box_positions((0.5, 0.1, 0.2), (0.3, 0.2, 0.1), (10.0, -20.0, 35.0), 0.05)
    out["box_orientations_R"] = viewer.box_orientations(viewer.rpy_matrix((10.0, -20.0, 35.0)), 90.0, 30.0, 45.0).R
    out["rpy_matrix"] = viewer.rpy_matrix((10.0, -20.0, 35.0))
    out["matrix_rpy"] = viewer.matrix_rpy(out["rpy_matrix"])
    out["wxyz_matrix"] = viewer.wxyz_matrix((0.9, 0.1, -0.3, 0.2))
    out["rpy_matrices"] = placement.rpy_matrices(np.deg2rad([[10.0, -20.0, 35.0], [0, 0, 90]]))
    out["workbox_points"] = placement.WorkBox((0.6, 0.4, 0.2), (0.5, 0.1, 0.1), 0.3).points(0.05)
    grid = sampling.Box((0.5, 0.0, 0.1), (0.4, 0.6, 0.0)).grid(0.1)
    for yaw in (0.0, 90.0, 37.0):
        out[f"tool_down_{yaw:g}"] = tool_down(grid, yaw)
    np.savez_compressed(HERE / "generators_golden.npz", **out)

    result = rr.analyze(ur5e(), steps_across=4, n_fk=2_000, joint_cells=11)
    folder = HERE / "result_v3_ur5e"
    shutil.rmtree(folder, ignore_errors=True)
    result.save(folder)
    print(sorted(out), result.summary()["reach"])


if __name__ == "__main__":
    main()
