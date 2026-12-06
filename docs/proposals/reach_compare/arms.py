"""The arms compared in the reach-compare proposals (2026-12-06), and where their saved results live.

UR3e / UR5e / UR10e use robot_reach's own closed-form `ur5e(dh=...)`, fed each model's published DH table:
Universal Robots, "DH parameters for calculations of kinematics and dynamics",
https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/
(e-Series rows; metres). The UR5e row is identical to `robot_reach.robots.spatial.UR5E_DH`.

WHY one absolute `STEP` and one `OrientationSet.sample()` for every arm (fairness): `analyze`'s default grid is
`steps_across` of each arm's own extent, so a UR3e would get a 3x finer voxel than a UR10e and its levels would be
judged at a different resolution. Same step (m) + same 132 orientations = the levels mean the same thing.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from robot_reach.robots import shoulder3, ur5e

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "out" / "reach_compare"  # out/ is gitignored: results are recomputed, never committed
STEP = 0.075  # m, the same voxel for every arm

UR_DH = {
    "ur3e": {"d1": 0.15185, "a2": -0.24355, "a3": -0.2132, "d4": 0.13105, "d5": 0.08535, "d6": 0.0921},
    "ur5e": {"d1": 0.1625, "a2": -0.425, "a3": -0.3922, "d4": 0.1333, "d5": 0.0997, "d6": 0.0996},
    "ur10e": {"d1": 0.1807, "a2": -0.6127, "a3": -0.57155, "d4": 0.17415, "d5": 0.11985, "d6": 0.11655},
}
LABELS = {"ur3e": "UR3e", "ur5e": "UR5e", "ur10e": "UR10e", "shoulder3": "3-DOF shoulder"}
# one colour per robot, colour-blind safe (Okabe-Ito), used by every figure and the viewer
COLORS = {"ur3e": "#E69F00", "ur5e": "#0072B2", "ur10e": "#009E73", "shoulder3": "#CC79A7"}
LEVELS = ("reachable", "top_down", "hemisphere", "dexterous")
LEVEL_LABELS = {"reachable": "reachable", "top_down": "top-down", "hemisphere": "hemisphere", "dexterous": "dexterous"}


def make_arm(name: str):
    if name in UR_DH:
        arm = ur5e(dh=UR_DH[name])
        return dataclasses.replace(arm, name=name, description=f"{LABELS[name]}, closed-form IK (8 IK solutions), UR e-Series DH")
    if name == "shoulder3":
        return shoulder3()
    raise KeyError(name)


def rgb(name: str) -> tuple[int, int, int]:
    h = COLORS[name].lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
