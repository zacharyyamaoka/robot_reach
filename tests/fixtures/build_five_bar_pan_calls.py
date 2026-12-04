"""Build tests/fixtures/five_bar_pan_calls.npz: inputs recorded from a twin pick of bam_rack_twin (full_arm_pan.solve and
.fk, wrapped in a scratch copy of the box's pinned tree, 2026-12-04) and the PINNED code's outputs for them.

Run with the pinned tree's interpreter (it imports bam_rack_twin.hardware.full_arm_pan, bam_fivebar, five_bar):

    <tree>/.venv/bin/python tests/fixtures/build_five_bar_pan_calls.py <record.npz> <out.npz>

Rows: ``solve_in`` (N, 15) = tcp x y z, psi, theta, mount_yaw, j1 (NaN: free), family, iterations, tilt, belt rotvec x y z,
elbow, shoulder; ``solve_out`` (N, 26) = robot_reach.robots.five_bar_pan.solution_row's layout, from
full_arm_pan._solve_detail; ``fk_in`` (M, 10) = j1, j4 x y, j2, j3, w1 w2 w3, theta, mount_yaw; ``fk_out`` (M, 9).
4000 recorded solves (every distinct input when fewer) + 1000 of them re-asked on the other branches (elbow +1,
shoulder -1 when J1 is free, the other wrist family) + 5000 recorded fk calls. ``dot_fused`` records how this
machine's np.dot rounded (five_bar_pan_cpp.numpy_dot_is_fused): the outputs hold for that numpy kernel.
"""

import json
import math
import sys

import numpy as np
from bam_fivebar.bench import BenchFiveBar
from bam_rack_twin.hardware import full_arm_pan as fp

WHY = ("", "reach", "assembly")


def row_of(detail, tilt, family, elbow, shoulder):
    pose, why, miss = detail
    if pose is None:
        return [0.0, float(WHY.index(why)), miss] + [math.nan] * 19 + [0.0, float(family), float(elbow), float(shoulder)]
    return [1.0, 0.0, 0.0, pose.j1, *pose.j4, *pose.tree, *pose.motors, *pose.w, pose.gamma, pose.psi, pose.theta, *pose.tcp,
            pose.fold_margin, pose.tilt, float(pose.family), float(elbow), float(shoulder)]


def main(record: str, out: str) -> None:
    rec = np.load(record)
    bench_params = json.loads(str(rec["benches"]))
    assert len(bench_params) == 1, bench_params
    bench = BenchFiveBar()
    assert dict(bench.five_bar_params, closure_branch=bench.closure_branch, secondary_branch=bench.secondary_branch) == bench_params[0]
    raw = rec["solve_in"]
    distinct = np.unique(raw, axis=0)
    rng = np.random.default_rng(20261204)
    take = distinct if len(distinct) <= 4000 else distinct[np.sort(rng.choice(len(distinct), 4000, replace=False))]
    rows = [np.concatenate((r, (-1.0, 1.0))) for r in take]
    for r in take[rng.choice(len(take), min(1000, len(take)), replace=False)]:
        free = math.isnan(r[6])
        rows.append(np.concatenate((r[:7], (-r[7],), r[8:], (1.0, -1.0 if free else 1.0))))
    solve_in = np.array(rows)
    solve_out = []
    for r in solve_in:
        tcp, psi, theta, mount, j1, family, iterations, tilt, belt, elbow, shoulder = (
            r[0:3], r[3], r[4], r[5], r[6], int(r[7]), int(r[8]), r[9], r[10:13], int(r[13]), int(r[14]))
        fp._BELT_ROTVEC_BASE = np.array(belt)
        detail = fp._solve_detail(bench, tcp, psi, theta, claw_yaw_deg=0 if mount == 0.0 else 180, j1=None if math.isnan(j1) else j1,
                                  family=family, iterations=iterations, tilt=tilt, elbow=elbow, shoulder=shoulder)
        solve_out.append(row_of(detail, tilt, family, elbow, shoulder))
    fk_raw = np.unique(rec["fk_in"], axis=0)
    fk_in = fk_raw if len(fk_raw) <= 5000 else fk_raw[np.sort(rng.choice(len(fk_raw), 5000, replace=False))]
    fk_out = [np.concatenate(fp.fk(r[0], r[1:3], r[3], r[4], r[5:8], r[8], 0 if r[9] == 0.0 else 180)) for r in fk_in]
    x, y = rng.standard_normal(3), rng.standard_normal(3)
    dot_fused = int(float(np.dot(x, y)) == math.fma(x[2], y[2], math.fma(x[1], y[1], math.fma(x[0], y[0], 0.0))))
    np.savez_compressed(out, solve_in=solve_in, solve_out=np.array(solve_out, dtype=float), fk_in=fk_in, fk_out=np.array(fk_out),
                        dot_fused=np.array(dot_fused), recorded_solves=np.array(len(raw)), recorded_distinct=np.array(len(distinct)),
                        source=np.array("bam_rack_twin full_arm_pan @ bam_rig_runtime/armhold-next26 021271625, twin pick "
                                        "pick_lift_drop_twin_1201 --cycles 6 heightmap, plan worker off, 2026-12-04"))
    so = np.array(solve_out)
    print(json.dumps({"solve_rows": len(solve_in), "reached": int(so[:, 0].sum()), "why": {w: int((so[:, 1] == i).sum()) for i, w in enumerate(WHY)},
                      "fk_rows": len(fk_in), "recorded_solves": len(raw), "distinct": len(distinct), "dot_fused": dot_fused,
                      "free_j1": int(np.isnan(solve_in[:, 6]).sum()), "tilt_values": sorted(set(solve_in[:, 9].tolist()))[:6]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
