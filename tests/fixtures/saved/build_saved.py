"""Freeze files saved by the PREVIOUS formats (robot_reach main @ 181c795, before the core contract of 2026-12-06).

    python tests/fixtures/saved/build_saved.py      # ran ONCE, on main @ 181c795; never rebuilt

WHY frozen once (Zach, 2026-12-06: saved results readable forever): tests/test_saved_formats.py loads each file with
today's code. Rebuilding them from the new code would make the ruler the thing it measures. `expected.json` holds the
numbers main read back from them at save time, so the test checks values, not only that loading does not raise.

- `result_v3_sets/`       result.v3 + reach_map.v2 files, with the 12-06 named point sets: a lattice, a point and a
                          POSE set (one position, its own one orientation: a kind the new contract no longer makes).
- `rr.reach.npz`          a bare reach_map.v2 file (a 2-DOF position arm).
- `region_v1.json`        a WorkspaceRegion.spec() (robot_reach.region.v1).
- `sampler_v1.npz`        a PoseSampler file (robot_reach.pose_sampler.v1).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

import robot_reach as reach
from robot_reach import points
from robot_reach.robots import rr, ur5e

HERE = Path(__file__).resolve().parent
BUILT_FROM = "181c795"  # robot_reach main, before lane-a/core-contract


def main() -> None:
    arm = ur5e()
    tool = np.eye(4)
    tool[:3, :3] = np.diag([1.0, -1.0, -1.0])  # straight down
    tool[:3, 3] = (0.45, 0.10, 0.20)
    result = reach.analyze(arm, steps_across=3, n_fk=1_000, joint_cells=7,
                           orientations=reach.OrientationSet.sample(tilt_step_deg=90, n_rolls=4),
                           points=[points.lattice("belt", reach.Box((0.5, 0.0, 0.1), (0.2, 0.2, 0.0)), 0.1),
                                   points.point("drop", (0.3, -0.4, 0.3)), points.pose("pick/01", tool)])
    folder = HERE / "result_v3_sets"
    shutil.rmtree(folder, ignore_errors=True)
    result.save(folder)

    two = rr()
    m = reach.reach_map(two, reach.Box.around(reach.fk_cloud(two, 400).points).grid(0.15))
    m.save(HERE / "rr")

    ws = result.workspace()
    region = ws.reachable
    (HERE / "region_v1.json").write_text(json.dumps(region.spec(), indent=2))
    region.to_sampler().save(HERE / "sampler_v1.npz")

    loaded = reach.load(folder)
    expected = {
        "built_from": BUILT_FROM,
        "result": {
            "schema": json.loads((folder / "result.json").read_text())["schema"],
            "bubble_positions": loaded.reach.n_positions, "bubble_orientations": loaded.reach.n_orientations,
            "bubble_code_counts": loaded.reach.code_counts(),
            "bubble_levels": np.bincount(loaded.reach.levels(), minlength=7).tolist(),
            "sets": {name: {"positions": mm.n_positions, "orientations": mm.n_orientations, "code_counts": mm.code_counts(),
                            "kind": loaded.point_set(name).kind} for name, mm in loaded.set_maps.items()},
            "summary_reach": loaded.summary()["reach"],
        },
        "rr": {"positions": m.n_positions, "orientations": m.n_orientations, "code_counts": m.code_counts()},
        "region": {"region": region.name, "grid_points": len(region), "ik_solutions": region.n_solutions},
        "sampler": {"poses": len(region.to_sampler()), "rows": int(len(region.to_sampler().q))},
    }
    (HERE / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    print(json.dumps(expected, indent=1)[:2000])


if __name__ == "__main__":
    main()
