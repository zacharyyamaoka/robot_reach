"""Modules that left robot_reach on 2026-12-06: importing one raises ImportError naming its new home.

WHY (Zach, 2026-12-06: "Lets keep the ready pose solvers separate from robot reach… robot reach can stand by itself; the
ready pose solvers are an add-on"; "placement and mounting / ready, rest, goals / pick_viewer / camera_view — agreed this
is scope creep, remove it from this package"): the add-ons import robot_reach, never the reverse, so this finder only
names where they went. It never imports them (that would be the dependency inversion the split removes).
"""

from __future__ import annotations

import importlib.abc
import sys

MOVED = {
    **{m: "robot_placement" for m in ("placement", "placement_viewer", "mounting", "mounting_viewer")},
    **{m: "robot_ready_pose" for m in ("ready", "ready_viewer", "rest", "rest_viewer", "rest_plots", "goals", "pick_viewer",
                                       "camera_view")},
}


class _MovedFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        package, _, name = fullname.partition(".")
        if package == "robot_reach" and name in MOVED:
            raise ImportError(f"robot_reach.{name} moved to {MOVED[name]}.{name} on 2026-12-06 (an add-on package that imports "
                              f"robot_reach): `pip install {MOVED[name].replace('_', '-')}` and `from {MOVED[name]} import {name}`",
                              name=fullname)
        return None


def install() -> None:
    if not any(isinstance(f, _MovedFinder) for f in sys.meta_path):
        sys.meta_path.append(_MovedFinder())
