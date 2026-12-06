"""Viewer and overlay behaviour without a browser (the browser pass is the headless-viser review)."""

from __future__ import annotations

import types

import numpy as np
import pytest

import robot_reach as rr
from robot_reach.overlay import add_reach_map
from robot_reach.robots import pendulum, rr as rr_arm, ur5e

viser = pytest.importorskip("viser")


@pytest.fixture(scope="module")
def results():
    from robot_reach import OrientationSet

    small = rr.analyze(ur5e(), floor_z=0.0, step=0.25, orientations=OrientationSet.sample(tilt_step_deg=90, n_rolls=4))
    return {"ur5e": small, "rr": rr.analyze(rr_arm(), floor_z=-0.15), "pendulum": rr.analyze(pendulum())}


def test_click_selects_and_steps_through_solutions(results):
    from robot_reach.viewer import ReachViewer

    v = ReachViewer(results)
    try:
        v.mount("ur5e")
        v._on_voxel_click(types.SimpleNamespace(instance_index=0))
        assert v.sel_point == int(v.visible_index[0])
        n = len(v.sel_solutions)
        assert n >= 1 and v.overlay._dim  # voxels dim so the arm shows
        v._step_solution(+1)
        assert v.g_sol.value == (2 if n > 1 else 1)
        o, b, q = v.sel_solutions[v.g_sol.value - 1]
        # the arm is drawn at exactly the selected solution and FK lands on the target
        T, _ = v.arm.forward(q[None])
        assert np.allclose(T[0, :3, 3], v.reach.positions[v.sel_point], atol=1e-4)
        v._clear_selection()
        assert v.sel_point is None and not v.overlay._dim
    finally:
        v.stop()


def test_next_draws_the_arm_once_at_the_solution(results):
    """Next poses the arm ONCE, exactly at the solution; the Jog sliders follow it without redrawing (2026-12-06: each slider
    assignment re-posed the arm, 7 draws per Next, ~5 s a step on bam_fb_v2's CAD meshes in headless Chrome)."""
    from robot_reach.viewer import ReachViewer

    v = ReachViewer(results)
    try:
        v.mount("ur5e")
        p = int(max(range(len(v.visible_index)), key=lambda i: len(v.reach.solutions(int(v.visible_index[i])))))
        v._on_voxel_click(types.SimpleNamespace(instance_index=p))
        assert len(v.sel_solutions) >= 2
        drawn = []
        real = v._draw_arm
        v._draw_arm = lambda q, *a, **k: (drawn.append(None if q is None else np.array(q, float)), real(q, *a, **k))[1]
        v._step_solution(+1)
        q = v.sel_solutions[v.g_sol.value - 1][2]
        assert len(drawn) == 1 and np.array_equal(drawn[0], q) and np.array_equal(v.arm_q, q)
        assert np.allclose([h.value for h in v.g_jog], np.clip(np.rad2deg(q), [h.min for h in v.g_jog], [h.max for h in v.g_jog]))
        drawn.clear()
        v.g_jog[0].value = v.g_jog[0].value + 1.0  # a Jog by hand still redraws
        assert len(drawn) == 1
    finally:
        v.stop()


def test_cut_poi_box_and_arm_switching(results):
    from robot_reach.viewer import ReachViewer

    v = ReachViewer(results)
    try:
        v.mount("ur5e")
        full = len(v.visible_index)
        v.g_cut.value = "y"
        v._cut_changed()
        assert 0 < len(v.visible_index) < full
        v._run_tool("Drop POI")
        assert v.layer_reach.n_positions == 1 and "POI" in v.g_tool_md.content
        v.g_box_step.value = 0.1
        v._run_tool("Compute box")
        assert v.layer_reach.n_positions > 1 and "of the box" in v.g_tool_md.content
        v._run_tool("Back to full map")
        assert v.layer_reach is None
        v.mount("pendulum")
        v.g_jog[0].value = 90.0
        v._jog_changed()
        assert "OK" in v.g_jog_md.content  # straight up: no gravity torque
        v.g_jog[0].value = 0.0
        v._jog_changed()
        assert "torque" in v.g_jog_md.content
    finally:
        v.stop()


def test_overlay_draws_into_a_foreign_server(results):
    server = viser.ViserServer(host="127.0.0.1", port=0, verbose=False)
    try:
        server.scene.add_frame("/facility/robot_1", position=(2.0, 0.0, 0.0))
        picked = []
        ov = add_reach_map(server, results["ur5e"].reach, parent_frame="/facility/robot_1/reach", on_select=picked.append)
        n_all = len(ov.shown_index)
        ov.kind = "dexterous"
        assert len(ov.shown_index) <= n_all
        ov.update(blob=True, color_by="IK solutions")
        ov._clicked(types.SimpleNamespace(instance_index=0))
        assert picked == [int(ov.shown_index[0])]
        ov.visible = False
        assert len(ov.shown_index) == 0
        ov.remove()
    finally:
        server.stop()


def test_point_sets_get_one_checkbox_each_and_toggle_their_drawing():
    from robot_reach import OrientationSet, points
    from robot_reach.viewer import ReachViewer

    result = rr.analyze(ur5e(), rr.ReachConfig(step=0.25), orientations=OrientationSet.sample(tilt_step_deg=90, n_rolls=4), positions=[
        points.lattice("belt", rr.Box((0.55, 0.0, 0.1), (0.2, 0.3, 0.1)), step=0.1), points.point("pick", (0.5, 0.0, 0.15)),
        points.point("too_far", (1.3, 0.0, 0.1))])
    v = ReachViewer(result)
    try:
        assert list(v.g_sets) == ["bubble", "belt", "pick", "too_far"]
        assert v.g_sets["belt"].label.startswith("belt · 24 pts @ 100 mm · top-down")
        assert v.g_sets["pick"].label.startswith("pick · 1 pt · top-down")
        assert v.g_sets["too_far"].label == "too_far · 1 pt · top-down 0 %"
        belt = v.set_overlays["belt"]
        assert belt.visible and len(belt.shown_index) > 0 and belt.step == pytest.approx(0.1)
        v._set_toggled("belt", False)
        assert not v.set_overlays["belt"].visible and len(v.set_overlays["belt"].shown_index) == 0
        v._set_toggled("bubble", False)
        assert len(v.overlay.shown_index) == 0 and len(v.visible_index) == 0
        v._set_toggled("bubble", True)
        assert len(v.overlay.shown_index) > 0
        v._set_toggled("belt", True)
        assert len(v.set_overlays["belt"].shown_index) > 0
    finally:
        v.stop()


def test_a_saved_pose_set_from_before_the_contract_still_draws_as_a_pose():
    """tests/fixtures/saved/result_v3_sets was written by main @ 181c795 with a `points.pose` set (since removed)."""
    from pathlib import Path

    from robot_reach.viewer import ReachViewer

    result = rr.load(Path(__file__).parent / "fixtures" / "saved" / "result_v3_sets")
    v = ReachViewer(result)
    try:
        assert list(v.g_sets) == ["bubble", "belt", "drop", "pick/01"]
        assert v.g_sets["pick/01"].label == "pick/01 · pose ✓ 8 IK solutions"
    finally:
        v.stop()
