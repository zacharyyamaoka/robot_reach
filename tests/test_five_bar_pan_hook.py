"""five_bar_pan_hook.drop_in_solve: full_arm_pan.solve's signature and pose, on robot_reach, Python and C++ by the line.

Checked against the pinned full_arm_pan's outputs in the fixture (the default branch rows: what the planner asks)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from robot_reach.robots.five_bar_pan_cpp import exact_fma
import pytest

from robot_reach.robots.five_bar_pan_hook import drop_in_solve

FIXTURE = Path(__file__).parent / "fixtures" / "five_bar_pan_calls.npz"


@dataclass
class PanPose:  # bam_rack_twin full_arm_pan.PanPose's fields
    j1: float
    j4: np.ndarray
    tree: np.ndarray
    motors: np.ndarray
    w: np.ndarray
    gamma: float
    psi: float
    theta: float
    tcp: np.ndarray
    fold_margin: float = math.nan
    notes: dict = field(default_factory=dict)
    tilt: float = 0.0
    lean: float = 0.0
    family: int = 1


class Bench:  # bam_fivebar.BenchFiveBar's numbers
    five_bar_params = {"L_l1": 0.24, "L_l2": 0.299658, "L_c1": 0.12, "L_c2": 0.26, "L_shoulder": 0.1375 - 0.0505, "L_elbow": 0.12,
                       "theta_elbow_offset": math.pi / 4.0}
    closure_branch = secondary_branch = -1


def same_bits(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    return np.array_equal(a[~np.isnan(a)].view(np.int64), b[~np.isnan(b)].view(np.int64))


@pytest.mark.parametrize("language", ["python", "cpp"])
def test_drop_in_matches_pinned_solve(language):
    if language == "cpp":  # skipped only when robot_msgs has no language module at all (PyPI 0.3.2), never when it is there
        pytest.importorskip("robot_msgs.language", reason="robot_msgs before 0.21 has no language line")
    data = np.load(FIXTURE)
    x, y = np.random.default_rng(1).standard_normal((2, 3))
    if int(float(np.dot(x, y)) == exact_fma(x[2], y[2], exact_fma(x[1], y[1], exact_fma(x[0], y[0], 0.0)))) != int(data["dot_fused"]):
        pytest.skip("the fixture's outputs were computed under the other np.dot rounding")
    belt = {"v": np.zeros(3)}
    solve = drop_in_solve(PanPose, belt_rotvec=lambda: belt["v"], mount_yaw_rad=lambda yaw: 0.0 if float(yaw) == 0.0 else math.pi,
                          language=language)
    assert solve.language.rows()[0]["ran"] == language, solve.language.report()
    bench = Bench()
    checked = 0
    for r, want in zip(data["solve_in"], data["solve_out"], strict=True):
        if r[13] != -1 or r[14] != 1:
            continue
        belt["v"] = r[10:13]
        pose = solve(bench, r[0:3], r[3], r[4], claw_yaw_deg=0 if r[5] == 0.0 else 180, j1=None if math.isnan(r[6]) else r[6],
                     family=int(r[7]), iterations=int(r[8]), tilt=r[9])
        if want[0] == 0:
            assert pose is None
        else:
            got = [pose.j1, *pose.j4, *pose.tree, *pose.motors, *pose.w, pose.gamma, pose.psi, pose.theta, *pose.tcp, pose.fold_margin, pose.tilt,
                   float(pose.family)]
            assert same_bits(got, want[3:24]) and pose.notes == {}
        checked += 1
    assert checked >= 4000
