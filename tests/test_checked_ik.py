"""Every IK call goes through the engine's re-checks (`reach.checked_inverse`), not only the reach map's.

WHY (2026-12-06, docs/proposals/api-layout-2026-12-06.md): ready.candidates, ready.zone_configurations and
goals.workspace_configurations called `arm.inverse` directly and never ran the FK round trip, so an IK that says OK
at the wrong pose was believed there. These tests hand them a lying IK: one extra slot that claims OK for a posture
inside the limits whose FK lands somewhere else. Written failing first (red on main @ ec659fe).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from robot_reach import goals, ready
from robot_reach.codes import Code
from robot_reach.robots import shoulder3

BOGUS = np.deg2rad([10.0, 30.0, -40.0])  # inside shoulder3's limits, no collision, FK nowhere near the targets


def lying_arm():
    arm = shoulder3()
    honest = arm.ik

    def ik(T):
        q, code = honest(T)
        lie_q = np.broadcast_to(BOGUS, (len(T), 1, 3))
        lie_code = np.full((len(T), 1), int(Code.OK), np.asarray(code).dtype)
        return np.concatenate([q, lie_q], axis=1), np.concatenate([code, lie_code], axis=1)

    return dataclasses.replace(arm, ik=ik)


def zone():
    return ready.Workspace(centre=(0.30, 0.0, 0.05), length=0.2, width=0.2, item_height=0.02, grid=3)


def is_bogus(Q):
    return np.all(np.abs(np.asarray(Q) - BOGUS) < 1e-9, axis=-1)


def test_the_lie_is_caught_by_the_engine():
    from robot_reach.reach import checked_inverse

    arm = lying_arm()
    T = ready.tool_down(zone().points(0.1, 3), 0.0)
    q, code = checked_inverse(arm, T)
    assert np.all(code[:, -1] == Code.FK_MISMATCH)  # the extra slot: OK by the solver, wrong by FK
    assert np.any(code[:, :-1] == Code.OK)  # the honest branches survive


def test_ready_candidates_never_keep_a_lying_ik_answer():
    Q, src = ready.candidates(lying_arm(), zone(), joint_samples=0, hand_step=0.1, heights=(0.1, 0.2))
    assert len(Q) > 0 and set(src) == {"hand"}
    assert not is_bogus(Q).any()


def test_ready_zone_configurations_never_mark_a_lying_answer_valid():
    Q, valid = ready.zone_configurations(lying_arm(), zone(), grid=3)
    assert valid.any()
    assert not (valid & is_bogus(Q)).any()


def test_goal_workspace_configurations_never_mark_a_lying_answer_valid():
    T = ready.tool_down(zone().points(0.1, 3), 0.0)
    Q, valid, _notes = goals.workspace_configurations(lying_arm(), goals.Workspace(targets=T, task="position"))
    assert valid.any()
    assert not (valid & is_bogus(Q)).any()
