"""robot_reach.pick_viewer with a fake PickSource: a click on a claw solves THAT grasp and shows every solution, one at a time."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("viser")

from robot_reach.pick_viewer import (  # noqa: E402
    Check,
    GraspProposal,
    PickScene,
    PickSolution,
    PickViewer,
    proposal_choices,
    solution_choices,
    visible_proposals,
)


def _T(x: float) -> np.ndarray:
    T = np.eye(4)
    T[0, 3] = x
    return T


class FakeSource:
    def __init__(self):
        self.calls = []

    def looks(self):
        return ["look A"]

    def load(self, look, progress):
        cube = (np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0]], float), np.array([[0, 1, 2]]))
        proposals = [GraspProposal(key=f"{o}|{r}", object_id=o, rank=r, label=f"yaw {r}", target=_T(0.1 * i + 0.01 * r),
                                   sections={"fixed": np.zeros((1, 2, 3)), "moving": np.ones((1, 2, 3)) * 0.01}, ok=r == 0)
                     for i, o in enumerate(("bottle", "cap")) for r in range(2)]
        return PickScene(title=look, parts=[("l1", *cube), ("hand", *cube)], rest_poses={"l1": np.eye(4), "hand": np.eye(4)},
                         proposals=proposals, surface=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float), count_md="N = 3",
                         toggles=(("Hand offset", True, "the hand's length"),),
                         branch_axes=(("J1 root", (("normal", True), ("flipped", True))),
                                      ("elbow", (("working", True), ("reflected", False)), True)),
                         preference={"branches": (("working", "elbow: working"), ("reflected", "elbow: reflected")), "ranks": (1, 2),
                                     "secondary": ("wrist by |W3|", True, "the pair's order by W3")})

    def solve(self, look, proposal, opening_mm, raw=False, options=None, mask=None, preference=None):
        self.calls.append((proposal.key, round(opening_mm, 1), raw))
        self.options = options
        self.mask = mask
        self.preference = preference
        mk = lambda ok, why: Check(name="reach", ok=ok, why=why, title="Five-bar reaches", hint="what it tests", kind="solver")  # noqa: E731
        return [PickSolution(label=f"{proposal.key} sol {k}", checks=(mk(k == 0, "" if k == 0 else "8 mm out"),),
                             part_poses={"l1": _T(k), "hand": _T(k)}, reached=k != 2, bad_parts=("l1",) if k else (),
                             frames=(("grasp pose", np.eye(4)), ("mount", _T(0.1))),
                             branch={"elbow": "working" if k != 1 else "reflected"})
                for k in range(3)]

    def retarget(self, look, proposal, opening_mm, target=None):
        return proposal if target is None else GraspProposal(**{**proposal.__dict__, "target": target})

    def reach(self, look, opening_mm, progress):
        return None


@pytest.fixture
def viewer():
    v = PickViewer(FakeSource(), port=0)
    v.wait_idle(30)
    yield v
    v.stop()


def test_opens_on_the_first_objects_top_grasp(viewer):
    assert viewer.selected.key == "bottle|0"
    assert viewer.source.calls[0][0] == "bottle|0"
    assert len(viewer.solutions) == 3 and viewer.index == 0  # the first passing one


def test_click_solves_that_grasp(viewer):
    viewer.h_open.value = 33.3
    viewer._clicked("cap|1")
    viewer.wait_idle(30)
    assert viewer.selected.key == "cap|1"
    assert viewer.source.calls[-1] == ("cap|1", 33.3, False)
    assert [s.label for s in viewer.solutions] == [f"cap|1 sol {k}" for k in range(3)]


def test_step_and_red_parts(viewer):
    assert viewer._shown == [0, 2]  # the dropdown follows the mask: the reflected elbow (1) is counted, not listed
    assert "1 hidden by the mask" in viewer.h_hidden.content
    assert len(viewer.h_solution.options) == 2
    assert viewer.source.mask == {"J1 root": {"normal", "flipped"}, "elbow": {"working"}}
    assert viewer._masks["elbow"]["reflected"].disabled  # locked axis: greyed
    viewer.step(1)
    assert viewer.index == 2 and viewer._part_colour["l1"] != viewer._part_colour["hand"]  # only the offending link red
    grey, red = viewer._part_handles["l1"]
    assert red.visible and not grey.visible
    assert "color:#d62828" in viewer.h_checks.content  # the failed check's row is red
    viewer.h_arm.value = False  # the Scene's Arm toggle hides it
    viewer._draw_solution()
    assert not red.visible and not grey.visible
    viewer.h_arm.value = True
    viewer.step(1)
    assert viewer.index == 0
    viewer._masks["J1 root"]["flipped"].value = False  # a mask change re-solves with it
    viewer._solve_selected(wait=True)
    assert viewer.source.mask["J1 root"] == {"normal"}


def test_opening_re_solves_live(viewer):
    import time

    n = len(viewer.source.calls)
    viewer.h_open.value = 41.0
    time.sleep(0.5)  # the debounce
    viewer.wait_idle(30)
    assert len(viewer.source.calls) > n and viewer.source.calls[-1][1] == 41.0  # no Re-solve button: the slider solves


def test_raw_toggle_asks_for_raw(viewer):
    viewer.h_raw.value = True
    viewer._solve_selected(wait=True)
    assert viewer.source.calls[-1][2] is True


def test_choices():
    props = FakeSource().load("x", print).proposals
    assert [p.key for p in visible_proposals(props, False)] == ["bottle|0", "cap|0"]
    assert len(visible_proposals(props, True)) == 4
    assert len(set(proposal_choices(props))) == 4
    sols = FakeSource().solve("x", props[0], 50.0)
    assert solution_choices(sols)[2].startswith("3/3 ✗ unreached")


def test_toggles_reach_the_source_and_markers_are_drawn(viewer):
    assert viewer.source.options == {"Hand offset": True}
    viewer._toggles["Hand offset"].value = False
    viewer._solve_selected(wait=True)
    assert viewer.source.options == {"Hand offset": False}
    assert len(viewer._marker_handles) == 6  # two 6-DOF frames, each with its label and leader line


def test_the_last_box_on_an_axis_stays_ticked(viewer):
    normal, flipped = viewer._masks["J1 root"]["normal"], viewer._masks["J1 root"]["flipped"]
    flipped.value = False
    viewer.wait_idle(30)
    normal.value = False
    viewer._mask_changed("J1 root", normal)
    assert normal.value  # re-ticked: at least one per axis
    flipped.value = True


def test_the_opening_is_debounced_and_the_preference_reaches_the_source(viewer):
    import time

    viewer.wait_idle(30)
    assert viewer.source.preference == {"ranks": {"working": 1, "reflected": 2}, "secondary": True}  # the arm's table, as shown
    n = len(viewer.source.calls)
    for mm in (30.0, 31.0, 32.0, 33.0):  # a drag: four values inside the debounce window
        viewer.h_open.value = mm
    time.sleep(0.6)
    viewer.wait_idle(30)
    assert len(viewer.source.calls) - n == 1 and viewer.source.calls[-1][1] == 33.0  # one solve, at the value it rested on
    viewer._pref_numbers["reflected"].value = 1  # Zach types 1 next to the reflected elbow
    viewer.wait_idle(30)
    assert viewer.source.preference["ranks"] == {"reflected": 1, "working": 2}
    assert viewer._pref_numbers["working"].value == 2  # the others shift
