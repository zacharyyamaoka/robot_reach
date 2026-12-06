"""Screenshots of every viewer prototype, from the real running servers (the real ReachViewer, subclassed) in headless
Chrome; never a visible window.

    uv run --project /home/bam/robot_reach --extra viz --with scipy --with playwright==1.55.0 \
        python docs/proposals/invalid_points/record.py OUT_DIR [p1 p2 p3 p4 p5]

Picks the inspected points from the policy traces (a point the joint limits alone block, one inside the camera box, ...)
and writes record-log.json: every shot, its command line, the page errors (must be empty) and the points picked.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import robot_reach as rr
from arms import OUT
from policy_trace import RULES, PolicyTrace
from shoot import browse, serve

PY = sys.executable
VIEW = (1440, 980)


def pick(name: str, rule: str) -> str:
    """x,y,z of a point the rule alone blocks (the most central one, so the camera sees it)."""
    tr = PolicyTrace.load(OUT / name / "policy.trace.npz")
    m = rr.load(OUT / name, rebuild_arm=False).reach
    idx = np.nonzero(tr.blocking_rule() == RULES.index(rule))[0]
    p = idx[np.argmin(np.linalg.norm(m.positions[idx] - m.positions.mean(0), axis=1))]
    return ",".join(f"{v:.4f}" for v in m.positions[p])


def shoot(out: Path, log: dict, key: str, args: list[str], steps):
    cmd = [PY, *args]
    with serve(cmd) as url, browse(url, viewport=VIEW) as page:
        page.ready(9000)
        steps(page)
        log["shots"][key] = {"cmd": " ".join(args), "errors": list(page.errors)}
        print(key, "errors:", page.errors, flush=True)


def p1(out, log):
    def a(page):
        page.zoom(-500)
        page.shot(out / "p1-01-ur-unreachable.png")
        page.check("no IK solution · 770", False, 3000)
        page.shot(out / "p1-02-ur-policy-only.png")
    shoot(out, log, "p1-ur", ["p1_failure_layer.py", "ur5e_cell"], a)
    shoot(out, log, "p1-ur-partial", ["p1_failure_layer.py", "ur5e_cell", "--points", "partial", "--hide", "NO_SOLUTION"],
          lambda page: (page.zoom(-500), page.shot(out / "p1-03-ur-partial.png")))
    shoot(out, log, "p1-shoulder3", ["p1_failure_layer.py", "shoulder3"], lambda page: (page.zoom(-300), page.shot(out / "p1-04-shoulder3.png")))
    shoot(out, log, "p1-five_bar", ["p1_failure_layer.py", "five_bar"], lambda page: page.shot(out / "p1-05-five-bar.png"))


def p2(out, log):
    shoot(out, log, "p2-ur-voids", ["p2_holes.py", "ur5e_cell", "--level", "four_dof", "--by-reason"],
          lambda page: (page.zoom(-500), page.shot(out / "p2-01-ur-topdown-voids.png")))
    shoot(out, log, "p2-ur-layers", ["p2_holes.py", "ur5e_cell", "--level", "hemisphere", "--kind", "holes per layer"],
          lambda page: (page.zoom(-500), page.shot(out / "p2-02-ur-hemisphere-layers.png")))
    shoot(out, log, "p2-shoulder3", ["p2_holes.py", "shoulder3", "--kind", "holes per layer", "--by-reason"],
          lambda page: (page.zoom(-300), page.shot(out / "p2-03-shoulder3-layers.png")))


def p3(out, log):
    pts = {"ur_joint_limit": pick("ur5e_cell", "joint_limit"), "ur_camera": "0.3438,0.3125,0.5438",
           "five_bar_joint_limit": pick("five_bar", "joint_limit"), "shoulder3_torque": pick("shoulder3", "torque")}
    log["points"] = pts
    shoot(out, log, "p3-ur-joint", ["p3_why_panel.py", "ur5e_cell", "--select", pts["ur_joint_limit"]],
          lambda page: (page.zoom(-700), page.shot(out / "p3-01-ur-joint-limit.png")))
    shoot(out, log, "p3-ur-camera", ["p3_why_panel.py", "ur5e_cell", "--select", pts["ur_camera"]],
          lambda page: (page.zoom(-700), page.shot(out / "p3-02-ur-camera-box.png")))
    shoot(out, log, "p3-five-bar", ["p3_why_panel.py", "five_bar", "--select", pts["five_bar_joint_limit"]],
          lambda page: page.shot(out / "p3-03-five-bar-joint-limit.png"))
    shoot(out, log, "p3-shoulder3", ["p3_why_panel.py", "shoulder3", "--select", pts["shoulder3_torque"]],
          lambda page: (page.zoom(-400), page.shot(out / "p3-04-shoulder3-torque.png")))


def p4(out, log):
    def a(page):
        page.zoom(-500)
        page.shot(out / "p4-01-ur-audit.png")
        page.check("collision / floor", False, 4000)
        page.shot(out / "p4-02-ur-collision-off.png")
    shoot(out, log, "p4-ur", ["p4_policy_audit.py", "ur5e_cell"], a)
    shoot(out, log, "p4-ur-clear", ["p4_policy_audit.py", "ur5e_cell", "--clear-cm", "3"],
          lambda page: (page.zoom(-500), page.shot(out / "p4-03-ur-thinner-3cm.png")))
    shoot(out, log, "p4-shoulder3", ["p4_policy_audit.py", "shoulder3", "--torque", "1.2"],
          lambda page: (page.zoom(-300), page.shot(out / "p4-04-shoulder3-torque-1.2.png")))
    shoot(out, log, "p4-five-bar", ["p4_policy_audit.py", "five_bar", "--limit-deg", "10"],
          lambda page: page.shot(out / "p4-05-five-bar-limits-10.png"))


def p5(out, log):
    shoot(out, log, "p5-ur", ["p5_failure_plots.py", "view", "ur5e_cell"], lambda page: page.shot(out / "p5-01-ur-panel.png"))


def main(out: Path, which) -> int:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "record-log.json"
    log = json.loads(path.read_text()) if path.exists() else {"shots": {}}
    for name in which or ("p1", "p2", "p3", "p4", "p5"):
        globals()[name](out, log)
        path.write_text(json.dumps(log, indent=2))
    bad = {k: v["errors"] for k, v in log["shots"].items() if v["errors"]}
    print("page errors:", bad or "none")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2:]))
