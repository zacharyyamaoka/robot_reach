"""The one-line hook: a drop-in for bam_rack_twin's ``full_arm_pan.solve`` that runs robot_reach's five_bar_pan IK,
Python or C++ by robot_msgs.language's line (docs/five_bar_pan_hook.md).

Nothing here imports the planner: its pose class, its belt-tilt global and its claw-yaw words are handed in, so the
planner keeps owning them (CLAUDE.md: arm-specific adapters live with the arm). What comes back has the source's
signature ``solve(bench, tcp, psi, theta, *, claw_yaw_deg=0, j1=None, family=1, iterations=12, tilt=0.0)`` and
returns the same pose (or None) holding the same floats, bit for bit (tests/test_five_bar_pan_parity.py,
tests/test_cpp_parity_five_bar_pan.py, and the hook's own test).
"""

from __future__ import annotations

import os
from collections.abc import Callable

from .five_bar_pan import FiveBarPanArm, FiveBarPanIK

PART = "five_bar_pan_ik"



class _PythonOnly:
    """The record ``solve.language`` carries when robot_msgs has no language line: one row, Python, and why."""

    WHY = "robot_msgs has no language line here (before 0.21), so the Python IK runs"

    def rows(self) -> list[dict]:
        return [{"part": PART, "asked": "python", "ran": "python", "target": "robot_reach.robots.five_bar_pan:FiveBarPanIK",
                 "why": self.WHY}]

    def report(self) -> str:
        return f"language: asked python; 0 of 1 parts ran C++\n  {PART}  asked python  ran python  ({self.WHY})"


def drop_in_solve(pan_pose: Callable, *, belt_rotvec: Callable[[], object], mount_yaw_rad: Callable[[object], float],
                  language=None) -> Callable:
    """``full_arm_pan.solve`` on robot_reach. ``pan_pose``: the planner's pose class (called with the source's
    keyword fields); ``belt_rotvec()``: the session's belt tilt now (read at every call: the planner sets it per
    session); ``mount_yaw_rad(claw_yaw_deg)``: the claw's mount yaw. ``language``: robot_msgs.language's line (a word,
    a dict or a ``Language``); None reads ``$ROBOT_LANGUAGE`` (default "python"). The returned function carries
    ``.language`` (the Language record: ``.language.report()`` says what ran and why)."""

    asked = os.environ.get("ROBOT_LANGUAGE", "python") if language is None else language
    try:
        from robot_msgs.language import Language
    except ImportError:  # WHY: a robot_msgs before 0.21 (PyPI 0.3.2) has no language line; asked python, run the Python IK
        if asked != "python":
            raise
        line, part_class = _PythonOnly(), FiveBarPanIK
    else:
        line = Language.of(asked)
        part_class = line.choose(PART, FiveBarPanIK).load()
    parts: dict[int, tuple[object, object]] = {}  # id(bench) -> (bench kept alive, the part for its numbers)

    def solve(bench, tcp, psi: float, theta: float, *, claw_yaw_deg=0, j1: float | None = None, family: int = 1,
              iterations: int = 12, tilt: float = 0.0):
        held = parts.get(id(bench))
        if held is None or held[0] is not bench:
            held = parts[id(bench)] = (bench, part_class(FiveBarPanArm.from_bench(bench)))
        s = held[1].solve(tcp, psi, theta, mount_yaw=mount_yaw_rad(claw_yaw_deg), j1=j1, family=family, iterations=iterations,
                          tilt=tilt, belt_rotvec=belt_rotvec())
        if not s.reached:
            return None
        return pan_pose(j1=s.j1, j4=s.j4, tree=s.tree, motors=s.motors, w=s.w, gamma=s.gamma, psi=s.psi, theta=s.theta, tcp=s.tcp,
                        fold_margin=s.fold_margin, tilt=s.tilt, family=s.family, notes={})

    solve.language = line
    return solve
