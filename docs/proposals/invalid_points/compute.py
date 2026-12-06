"""Compute what every invalid-points prototype reads, and measure what a saved result already holds.

    taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach --extra viz --with scipy \
        python docs/proposals/invalid_points/compute.py [arm ...]

Per arm (arms.ARMS) into out/invalid_points/<arm>/: the normal saved result (`analyze` + `save`), then the policy
trace (`policy_trace.PolicyTrace`) full and slim, and numbers.json: code counts, the replay check (the trace must
rebuild the library's own codes exactly), storage sizes, holes, policy rejections by rule. Skips an arm whose result
exists (delete its folder to recompute).
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

import robot_reach as rr
from robot_reach.codes import Code

from arms import ARMS, CELL, OUT
from holes import find_holes
from policy_trace import BIT, RULES, PolicyTrace


def clearance_for(name):
    if name == "ur5e_cell":
        return lambda arm, q: np.minimum(*CELL.clearance(arm, q))
    return None


def measure(name: str) -> dict:
    folder = OUT / name
    factory, kwargs = ARMS[name]
    t = time.perf_counter()
    if (folder / "result.json").exists():
        result = rr.load(folder)
        t_analyze = None
    else:
        result = rr.analyze(factory(), **kwargs)
        result.save(folder)
        t_analyze = time.perf_counter() - t
    m = result.reach
    t = time.perf_counter()
    trace = PolicyTrace.compute(result, clearance_fn=clearance_for(name))
    t_trace = time.perf_counter() - t
    trace.save(folder / "policy.trace.npz")
    trace.save(folder / "policy.slim.npz", slim=True)
    replay = trace.replay(m.code)
    agree = float(np.mean(replay == m.code))
    mismatch = int(np.sum(replay != m.code))
    step = float(result.config["step"])
    reach = m.workspace("reachable")
    holes = find_holes(m.positions, step, reach)
    levels = {}
    for kind in ("reachable", "four_dof", "hemisphere", "dexterous"):
        if m.task == "position" and kind != "reachable":
            continue
        h = find_holes(m.positions, step, m.workspace(kind))
        levels[kind] = {"points": int(m.workspace(kind).sum()), "void_points": int(h.void.sum()), "voids": h.n_voids,
                        "slice_hole_points": int(h.slice_hole.sum()), "slice_holes": h.n_slice_holes}
    solver = trace.solver_reached()
    admitted = trace.admitted()
    blocking = trace.blocking_rule()
    answers_ok = trace.solver_code == Code.OK
    by_rule_answers = {r: int(np.sum(answers_ok & ((trace.failed & BIT[r]) > 0))) for r in RULES}
    final = trace.final_codes()
    first_fail = {Code(int(c)).name: int(n) for c, n in zip(*np.unique(final[answers_ok], return_counts=True))}
    sizes = {p.name: p.stat().st_size for p in sorted(folder.glob("*.npz"))}
    sizes["result.json"] = (folder / "result.json").stat().st_size
    return {
        "arm": name,
        "positions": m.n_positions, "orientations": m.n_orientations, "slots": m.n_branches,
        "targets": m.n_positions * m.n_orientations,
        "step_m": step,
        "seconds": {"analyze": t_analyze, "trace": round(t_trace, 2)},
        "branch_codes": m.code_counts(),
        "ok_solutions_stored": int(len(m.sol_index)),
        "answers": int(len(trace.flat)),
        "answers_solver_ok": int(answers_ok.sum()),
        "rejected_answers_q_dropped": int(answers_ok.sum() - len(m.sol_index)),
        "replay_agree": agree, "replay_mismatch_slots": mismatch,
        "fails_by_rule_all_checked": by_rule_answers,
        "first_fail_wins": first_fail,
        "multi_rule_answers": int(np.sum(answers_ok & (np.array([bin(int(v)).count('1') for v in (trace.failed & ~np.uint8(BIT['duplicate']))]) > 1))),
        "points": {"solver_reached": int(solver.sum()), "admitted": int(admitted.sum()), "rejected_by_policy": int((solver & ~admitted).sum()),
                   "reachable_in_map": int(reach.sum())},
        "blocked_points_by_rule": {("several" if k == -2 else RULES[k]): int(n) for k, n in zip(*np.unique(blocking[blocking != -1], return_counts=True))},
        "holes": {"void_points": int(holes.void.sum()), "voids": holes.n_voids, "slice_hole_points": int(holes.slice_hole.sum()),
                  "slice_holes": holes.n_slice_holes, "layer_axis": "xyz"[holes.layer_axis], "by_level": levels},
        "bytes": sizes,
    }


def main(names) -> int:
    out = {}
    for name in names or ARMS:
        out[name] = measure(name)
        n = out[name]
        print(f"{name}: {n['positions']} pts x {n['orientations']} x {n['slots']}; replay agree {n['replay_agree']:.6f} "
              f"({n['replay_mismatch_slots']} slots off); solver {n['points']['solver_reached']} admitted {n['points']['admitted']}; "
              f"holes 3d {n['holes']['void_points']} / layer {n['holes']['slice_hole_points']}; bytes {n['bytes']}", flush=True)
    path = OUT / "numbers.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
