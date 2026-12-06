"""Compute the reach maps the comparison prototypes read: out/reach_compare/<arm>/ (a normal saved result).

    taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach python docs/proposals/reach_compare/compute.py [arm ...]

Every arm: the same voxel `arms.STEP` and the default 132-orientation set (arms.py says why). Skips an arm whose
result exists (delete its folder to recompute).
"""

from __future__ import annotations

import sys
import time

import robot_reach as rr

from arms import OUT, STEP, UR_DH, make_arm

ARMS = (*UR_DH, "shoulder3")


def main(names) -> int:
    for name in names or ARMS:
        folder = OUT / name
        if (folder / "result.json").exists():
            print(f"{name}: kept {folder}")
            continue
        arm = make_arm(name)
        t = time.perf_counter()
        # WHY one joint pair at 31 cells: the comparison never reads joint maps; one keeps the saved result viewable.
        result = rr.analyze(arm, step=STEP, joint_axes=[(1, 2)], joint_cells=31)
        result.save(folder)
        s = result.summary()["reach"]
        print(f"{name}: {s['positions']} points x {s['orientations']} orientations in {time.perf_counter() - t:.1f} s; "
              f"levels {s['points_by_level']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
