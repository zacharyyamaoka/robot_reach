"""robot_reach.robots.five_bar_pan == bam_rack_twin's full_arm_pan, bit for bit, on calls recorded from a twin pick.

The fixture (tests/fixtures/five_bar_pan_calls.npz, built by tests/fixtures/build_five_bar_pan_calls.py with the box's
PINNED tree) holds ~5000 solve inputs and the pinned code's outputs - refusals ("reach", "assembly", their miss) and
NaN fields included - and 5000 fk calls. "Equal" here is stricter than np.array_equal: every non-NaN float has the same
64 bits (so -0.0 != 0.0) and the NaNs sit in the same places.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from robot_reach.robots.five_bar_pan_cpp import exact_fma
import pytest

from robot_reach.robots.five_bar_pan import FiveBarPanArm, FiveBarPanIK, solution_row

FIXTURE = Path(__file__).parent / "fixtures" / "five_bar_pan_calls.npz"
MAX_FIXTURE_BYTES = 1_500_000  # WHY: fixtures ride in git; the recorded calls must stay small


def same_bits(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    return np.array_equal(a[~np.isnan(a)].view(np.int64), b[~np.isnan(b)].view(np.int64))


@pytest.fixture(scope="module")
def calls():
    data = np.load(FIXTURE)
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal(3), rng.standard_normal(3)
    fused_here = int(float(np.dot(x, y)) == exact_fma(x[2], y[2], exact_fma(x[1], y[1], exact_fma(x[0], y[0], 0.0))))
    if fused_here != int(data["dot_fused"]):
        pytest.skip(f"the fixture's outputs were computed where np.dot rounds {'fused' if data['dot_fused'] else 'plain'}; "
                    "this machine's numpy rounds otherwise (rebuild the fixture here to compare)")
    return data


def solve_row(ik, r):
    tcp, psi, theta, mount, j1, family, iterations, tilt, belt, elbow, shoulder = (
        r[0:3], r[3], r[4], r[5], r[6], int(r[7]), int(r[8]), r[9], r[10:13], int(r[13]), int(r[14]))
    return solution_row(ik.solve(tcp, psi, theta, mount_yaw=mount, j1=None if math.isnan(j1) else j1, family=family,
                                 iterations=iterations, tilt=tilt, belt_rotvec=belt, elbow=elbow, shoulder=shoulder))


def test_fixture_is_small_and_covers_refusals():
    assert FIXTURE.stat().st_size < MAX_FIXTURE_BYTES
    data = np.load(FIXTURE)
    out = data["solve_out"]
    assert len(data["solve_in"]) >= 4500 and len(data["fk_in"]) >= 4500
    assert (out[:, 0] == 1).sum() > 100  # reached
    assert (out[:, 0] == 0).sum() > 100  # refused: the NaN branches
    assert set(np.unique(data["solve_in"][:, 13])) == {-1.0, 1.0}  # both RR elbows


def test_solve_matches_pinned_full_arm_pan_bit_for_bit(calls):
    ik = FiveBarPanIK(FiveBarPanArm())
    bad = [i for i, (r, want) in enumerate(zip(calls["solve_in"], calls["solve_out"], strict=True)) if not same_bits(solve_row(ik, r), want)]
    assert not bad, f"{len(bad)} of {len(calls['solve_in'])} solves differ from the pinned full_arm_pan, first row {bad[0]}"


def test_fk_matches_pinned_full_arm_pan_bit_for_bit(calls):
    ik = FiveBarPanIK()
    bad = [i for i, (r, want) in enumerate(zip(calls["fk_in"], calls["fk_out"], strict=True))
           if not same_bits(np.concatenate(ik.fk(r[0], r[1:3], r[3], r[4], r[5:8], r[8], r[9])), want)]
    assert not bad, f"{len(bad)} of {len(calls['fk_in'])} fk calls differ, first row {bad[0]}"


def test_arm_from_bench_is_the_default_arm():
    class Bench:  # bam_fivebar.BenchFiveBar's numbers (bench.py, 2026-12-04)
        five_bar_params = {"L_l1": 0.24, "L_l2": 0.299658, "L_c1": 0.12, "L_c2": 0.26, "L_shoulder": 0.1375 - 0.0505, "L_elbow": 0.12,
                           "theta_elbow_offset": math.pi / 4.0}
        closure_branch = secondary_branch = -1

    assert same_bits(FiveBarPanArm.from_bench(Bench()).packed(), FiveBarPanArm().packed())
