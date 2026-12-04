"""five_bar_pan_cpp.FiveBarPanIKCpp == five_bar_pan.FiveBarPanIK, bit for bit (the language line's parity test).

Same outside (public names), same floats: on the recorded twin calls, on 20000 random targets over every branch, tilt and
refusal, on fk, through solve_batch, and for the Python arithmetic the header re-implements (hypot, %, atan2).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from robot_reach.robots import five_bar_pan as reference
from robot_reach.robots import five_bar_pan_cpp as twin

FIXTURE = Path(__file__).parent / "fixtures" / "five_bar_pan_calls.npz"
BELT = np.array((0.0014367834879966844, 0.018394466274043238, 0.0))  # the twin session's belt tilt, recorded


def same_bits(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    return np.array_equal(a[~np.isnan(a)].view(np.int64), b[~np.isnan(b)].view(np.int64))


@pytest.fixture(scope="module")
def pair():
    why = twin.cpp_available()
    if why:
        pytest.fail(why)  # a parity test that cannot run is a FAIL, never a skip
    return reference.FiveBarPanIK(), twin.FiveBarPanIKCpp()


def random_calls(n, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        tcp = (rng.uniform(0.2, 0.7), rng.uniform(0.3, 0.75), rng.uniform(-0.3, 0.1))
        yield tcp, rng.uniform(-math.pi, math.pi), rng.uniform(0.0, 0.8), dict(
            mount_yaw=float(rng.choice([0.0, math.pi])), j1=None if rng.random() < 0.5 else float(rng.uniform(-0.6, 0.1)),
            family=int(rng.choice([1, -1])), tilt=float(rng.choice([0.0, 1.0, 0.5])), belt_rotvec=BELT,
            elbow=int(rng.choice([-1, 1])), shoulder=int(rng.choice([1, 1, -1])))


def test_same_outside():
    public = lambda cls: {n for n in dir(cls) if not n.startswith("_")}  # noqa: E731
    assert public(reference.FiveBarPanIK) == public(twin.FiveBarPanIKCpp)


def test_random_solves_bit_for_bit(pair):
    py, cpp = pair
    seen, bad = {"reached": 0, "reach": 0, "assembly": 0}, []
    for i, (tcp, psi, theta, kw) in enumerate(random_calls(20000)):
        a, c = py.solve(tcp, psi, theta, **kw), cpp.solve(tcp, psi, theta, **kw)
        seen["reached" if a.reached else a.why] += 1
        if not same_bits(reference.solution_row(a), reference.solution_row(c)):
            bad.append(i)
    assert not bad, f"{len(bad)} of 20000 differ, first {bad[0]}"
    assert min(seen.values()) > 500, seen


def test_nan_and_degenerate_inputs_bit_for_bit(pair):
    py, cpp = pair
    for tcp in ((math.nan, 0.5, 0.0), (0.4, math.nan, -0.1), (0.0, -0.04, 0.0), (0.4, 0.0, -0.04), (0.0, 0.0, 0.0)):
        for j1 in (None, 0.0, math.nan):
            for psi, theta in ((0.0, 0.0), (math.nan, 0.3), (1.0, math.nan)):
                kw = dict(j1=j1, tilt=1.0, belt_rotvec=BELT)
                assert same_bits(reference.solution_row(py.solve(tcp, psi, theta, **kw)), reference.solution_row(cpp.solve(tcp, psi, theta, **kw)))


def test_recorded_calls_bit_for_bit(pair):
    py, cpp = pair
    data = np.load(FIXTURE)
    for r in data["solve_in"]:
        kw = dict(mount_yaw=r[5], j1=None if math.isnan(r[6]) else r[6], family=int(r[7]), iterations=int(r[8]), tilt=r[9],
                  belt_rotvec=r[10:13], elbow=int(r[13]), shoulder=int(r[14]))
        assert same_bits(reference.solution_row(py.solve(r[0:3], r[3], r[4], **kw)), reference.solution_row(cpp.solve(r[0:3], r[3], r[4], **kw)))
    for r in data["fk_in"]:
        args = (r[0], r[1:3], r[3], r[4], r[5:8], r[8], r[9])
        assert same_bits(np.concatenate(py.fk(*args)), np.concatenate(cpp.fk(*args)))


def test_random_fk_bit_for_bit(pair):
    py, cpp = pair
    rng = np.random.default_rng(3)
    for _ in range(5000):
        args = (rng.uniform(-0.6, 0.1), (rng.uniform(-0.2, 0.5), rng.uniform(0.2, 0.6)), rng.uniform(-3, 3), rng.uniform(-3, 3),
                rng.uniform(-3, 3, 3), rng.uniform(0, 0.8), float(rng.choice([0.0, math.pi])))
        assert same_bits(np.concatenate(py.fk(*args)), np.concatenate(cpp.fk(*args)))


def test_batch_is_the_singles(pair):
    py, cpp = pair
    calls = list(random_calls(2000, seed=7))
    tcp = np.array([c[0] for c in calls])
    cols = {k: np.array([np.nan if c[3][k] is None else c[3][k] for c in calls]) for k in ("mount_yaw", "j1", "family", "tilt", "elbow", "shoulder")}
    psi, theta = np.array([c[1] for c in calls]), np.array([c[2] for c in calls])
    batch = cpp.solve_batch(tcp, psi, theta, belt_rotvec=BELT, **cols)
    singles = np.array([reference.solution_row(py.solve(*c[:3], **c[3])) for c in calls])
    assert same_bits(batch, singles)
    assert same_bits(py.solve_batch(tcp[:200], psi[:200], theta[:200], belt_rotvec=BELT, **{k: v[:200] for k, v in cols.items()}), singles[:200])


def test_python_arithmetic_primitives():
    rng = np.random.default_rng(5)
    scale = rng.choice([1e-300, 1e-5, 1.0, 1e5, 1e300], 50000)
    values = np.concatenate([rng.standard_normal(50000) * scale, [0.0, -0.0, math.inf, -math.inf, math.nan, 5e-324, 1e308]])
    for a, b in zip(values[:-1], values[1:]):
        a, b = float(a), float(b)
        assert same_bits(math.hypot(a, b), twin.py_hypot(a, b))
        if b != 0.0:
            assert same_bits(a % b, twin.py_mod(a, b))
        assert same_bits(math.atan2(a, b), twin.py_atan2(a, b))


def test_language_line_switches_it():
    # Skipped only when robot_msgs has no language module at all (PyPI 0.3.2), never when the module is there.
    pytest.importorskip("robot_msgs.language", reason="robot_msgs before 0.21 has no language line")
    from robot_msgs.language import Language, problems

    assert [p for p in problems("robot_reach") if "five_bar_pan" in p] == []
    language = Language.of("cpp")
    part = language.build("five_bar_pan_ik", reference.FiveBarPanIK)
    assert isinstance(part, twin.FiveBarPanIKCpp), language.report()
    assert isinstance(Language.of("python").build("five_bar_pan_ik", reference.FiveBarPanIK), reference.FiveBarPanIK)
