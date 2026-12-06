"""Viewer and overlay behaviour without a browser (the browser pass is the headless-viser review)."""

from __future__ import annotations

import types

import numpy as np
import pytest

import robot_reach as rr
from robot_reach.overlay import add_reach_map
from robot_reach.codes import Code
from robot_reach.robots import five_bar, pendulum, rr as rr_arm, ur5e

viser = pytest.importorskip("viser")


@pytest.fixture(scope="module")
def results():
    from robot_reach import OrientationSet

    small = rr.analyze(ur5e(), floor_z=0.0, step=0.25, orientations=OrientationSet.sample(tilt_step_deg=90, n_rolls=4))
    return {"ur5e": small, "rr": rr.analyze(rr_arm(), floor_z=-0.15), "pendulum": rr.analyze(pendulum())}


def _point_with_failures(reach):
    """A grid point that has working AND rejected (non-PAD) answers at one orientation."""
    for p in range(reach.n_positions):
        c = reach.code[p]
        for o in range(reach.n_orientations):
            if np.any(c[o] == Code.OK) and np.any((c[o] != Code.OK) & (c[o] != Code.PAD)):
                return p, o
    raise AssertionError("no point with both")


def test_click_selects_and_the_two_steppers_walk_separately(results):
    """Step orientation keeps the IK configuration and walks the orientations it works at; Step IK solution keeps the
    orientation and walks every answer there (Zach, 2026-12-06)."""
    from robot_reach.viewer import ReachViewer

    v = ReachViewer(results)
    try:
        v.mount("ur5e")
        v._on_voxel_click(types.SimpleNamespace(instance_index=0))
        assert v.sel_point == int(v.visible_index[0])
        assert v.overlay._dim and v.sel_answer.ok  # voxels dim so the arm shows; the first shown answer works
        key, o0 = v.sel_key, v.sel_o
        assert key[0] == "config"
        ori, ik = v.stepper_labels()
        assert ori == f"orientation 1/{len(v.sel_walk)}" and ik == f"IK solution 1/{len(v.sel_at)}"
        # Step orientation: same IK configuration at every step, and the walk is exactly where it works
        seen = set()
        for _ in range(len(v.sel_walk)):
            a = v.sel_answer
            assert a.ok and a.config == key[1] and v.sel_key == key
            seen.add(v.sel_o)
            v.step_orientation(+1)
        assert v.sel_o == o0 and seen == set(v.sel_walk)
        tilt = v.reach.orientations.tilt
        assert list(tilt[v.sel_walk]) == sorted(tilt[v.sel_walk])  # straight down first
        # Step IK solution: same orientation, every answer there, working ones first
        o = v.sel_o
        codes = []
        for _ in range(len(v.sel_at)):
            assert v.sel_o == o
            codes.append(v.sel_answer.code)
            v.step_ik_solution(+1)
        assert sorted(codes, key=lambda c: c != Code.OK) == codes
        assert len(codes) == int(np.sum(v.reach.code[v.sel_point, o] != Code.PAD))
        # the arm is drawn at exactly the shown working solution and FK lands on the target
        v._goto_answer(0)
        T, _ = v.arm.forward(v.sel_answer.q[None])
        assert np.allclose(T[0, :3, 3], v.reach.positions[v.sel_point], atol=1e-4) and np.array_equal(v.arm_q, v.sel_answer.q)
        v._clear_selection()
        assert v.sel_point is None and not v.overlay._dim
    finally:
        v.stop()


def test_a_step_draws_the_arm_once_at_the_solution(results):
    """A step poses the arm ONCE, exactly at the solution; the Jog sliders follow it without redrawing (2026-12-06: each slider
    assignment re-posed the arm, 7 draws per Next, ~5 s a step on bam_fb_v2's CAD meshes in headless Chrome)."""
    from robot_reach.viewer import ReachViewer

    v = ReachViewer(results)
    try:
        v.mount("ur5e")
        p = int(max(range(len(v.visible_index)), key=lambda i: len(v.reach.solutions(int(v.visible_index[i])))))
        v._on_voxel_click(types.SimpleNamespace(instance_index=p))
        assert len(v.sel_walk) >= 2
        drawn = []
        real = v._draw_arm
        v._draw_arm = lambda q, *a, **k: (drawn.append(None if q is None else np.array(q, float)), real(q, *a, **k))[1]
        v.step_orientation(+1)
        q = v.sel_answer.q
        assert len(drawn) == 1 and np.array_equal(drawn[0], q) and np.array_equal(v.arm_q, q)
        assert np.allclose([h.value for h in v.g_jog], np.clip(np.rad2deg(q), [h.min for h in v.g_jog], [h.max for h in v.g_jog]))
        drawn.clear()
        v.g_jog[0].value = v.g_jog[0].value + 1.0  # a Jog by hand still redraws
        assert len(drawn) == 1
    finally:
        v.stop()


def test_rejected_answers_show_their_stored_reason_without_solving(results, monkeypatch):
    """Every answer's reason comes from the stored (P, O, S) codes: with IK patched to raise, stepping still says why each
    one fails (robot_msgs IKFailure name + plain words) and that no joints came back to draw it."""
    from robot_reach.arm import Arm
    from robot_reach.failures import reason_text
    from robot_reach.viewer import ReachViewer

    v = ReachViewer(results)
    try:
        v.mount("ur5e")
        p, o = _point_with_failures(v.reach)

        def boom(*_a, **_k):
            raise AssertionError("IK was called")

        monkeypatch.setattr(Arm, "inverse", boom)
        v._select(p)
        v._goto_orientation(v.sel_walk.index(o)) if o in v.sel_walk else None
        if v.sel_o != o:  # reach o through the orientation stepper's full walk
            v.sel_key = None
            v.sel_walk = v.answers.orientation_walk(None)
            v._goto_orientation(v.sel_walk.index(o))
        stored = v.reach.code[p, o]
        rejected = 0
        for _ in range(len(v.sel_at)):
            a = v.sel_answer
            assert a.code == int(stored[a.slot])
            if not a.ok:
                rejected += 1
                assert reason_text(a.code) in v.g_sol_md.content and "no joints returned" in v.g_sol_md.content
                assert Code(a.code).failure.name in v.g_sol_md.content
                assert v.arm_q is None  # nothing to draw
            v.step_ik_solution(+1)
        assert rejected == int(np.sum((stored != Code.OK) & (stored != Code.PAD))) > 0
    finally:
        v.stop()


def test_rejected_answer_is_drawn_as_a_ghost_when_the_solver_returns_joints(results):
    """The five-bar's IK returns joints for its failed slots: the rejected answer is drawn red, its reason the stored one."""
    from robot_reach.viewer import ReachViewer

    fb = rr.analyze(five_bar(), rr.ReachConfig(step=0.03))
    v = ReachViewer(fb)
    try:
        p = int(np.nonzero(fb.reach.valid_mask[:, 0])[0][0])
        v._select(p)
        while v.sel_answer.ok:
            v.step_ik_solution(+1)
        assert v.arm_ghost and v.arm_q is not None and "red ghost" in v.g_sol_md.content
        assert np.allclose(v.arm_q, v.arm.inverse(fb.reach.target(p, 0)[None])[0][0, v.sel_answer.slot])
    finally:
        v.stop()


def test_point_answers_order_and_labels(results):
    from robot_reach.viewer_state import PointAnswers, step_index, step_label

    reach = results["ur5e"].reach
    p, o = _point_with_failures(reach)
    pa = PointAnswers(reach, p)
    at = pa.answers_at(o)
    assert [a.slot for a in at if a.ok] == sorted(a.slot for a in at if a.ok) and at[0].ok
    assert all(not a.ok for a in at[sum(a.ok for a in at):])
    assert {a.slot for a in at} == set(np.nonzero(reach.code[p, o] != Code.PAD)[0].tolist())
    first_ok = at[0]
    walk = pa.orientation_walk(pa.key_of(first_ok))
    assert o in walk and all(pa.works(pa.key_of(first_ok), w) is not None for w in walk)
    assert pa.orientation_walk(("config", 255)) == pa.order  # works nowhere: every orientation
    assert step_index(7, 8, +1) == 0 and step_index(0, 8, -1) == 7 and step_label(2, 16) == "3/16" and step_label(0, 0) == "0/0"


def test_holes_count_on_a_fixture():
    """A hollow cube (one enclosed cell) and a tube open at both ends: the cell is a 3-D void AND a layer hole; the tube's
    core is a hole in each of its layers but no void (it reaches the outside)."""
    from robot_reach.holes import find_holes, label

    g = np.stack(np.meshgrid(*[np.arange(5)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float) * 0.1
    ijk = np.round(g / 0.1).astype(int)
    inside = np.all((ijk >= 1) & (ijk <= 3), axis=1) & ~np.all(ijk == 2, axis=1)  # a 3x3x3 shell round (2, 2, 2)
    h = find_holes(g, 0.1, inside)
    assert h.n_voids == 1 and h.void.sum() == 1 and np.all(ijk[h.void] == 2)
    assert h.n_slice_holes == 1 and h.slice_hole.sum() == 1
    tube = np.all((ijk[:, :2] >= 1) & (ijk[:, :2] <= 3), axis=1) & ~np.all(ijk[:, :2] == 2, axis=1)
    h = find_holes(g, 0.1, tube)
    assert h.n_voids == 0 and h.n_slice_holes == 5 and h.slice_hole.sum() == 5
    lab, n = label(np.array([[1, 1, 0, 1], [0, 0, 0, 1], [1, 0, 1, 1]], bool))
    assert n == 3 and lab[0, 0] == lab[0, 1] and lab[0, 3] == lab[2, 2] != lab[2, 0]


def test_points_panel_is_the_config_payload():
    """The Points panel's fields round-trip through ReachConfig, the Python shown is that config, and Compute records it."""
    from robot_reach.viewer import ReachViewer
    from robot_reach.viewer_state import PointsFields, config_python

    f = PointsFields(generator="sphere", step_mm=(40.0, 40.0, 20.0), down=(0.0, 0.0, -1.0), tilt_step_deg=30.0, roll_step_deg=90.0,
                     max_tilt_deg=120.0)
    cfg = f.to_config(rr.ReachConfig(n_fk=5000, floor_z=0.0))
    assert cfg.step == (0.04, 0.04, 0.02) and cfg.grid_shape == "sphere" and cfg.n_fk == 5000 and cfg.floor_z == 0.0
    assert cfg.orientation == rr.OrientationConfig(tilt_step_deg=30.0, roll_step_deg=90.0, max_tilt_deg=120.0)
    assert PointsFields.from_config(cfg) == f
    assert rr.ReachConfig.from_json(cfg.to_json()) == cfg
    boxed = PointsFields(generator="your box", box_center=(0.3, 0.0, 0.2), box_size=(0.2, 0.0, 0.2)).to_config()
    assert boxed.box == ((0.3, 0.0, 0.2), (0.2, 0.0, 0.2)) and PointsFields.from_config(boxed).generator == "your box"
    code = config_python(cfg)
    assert "step=(0.04, 0.04, 0.02)" in code and "grid_shape='sphere'" in code and "tilt_step_deg=30" in code
    with pytest.raises(ValueError):
        PointsFields(down=(0.0, 0.0, 0.0)).to_config()

    v = ReachViewer(rr.analyze(five_bar(), rr.ReachConfig(step=0.03)))
    try:
        assert v._fields() == v._fields_base and v.g_pts_compute.disabled
        v.g_step.value = (40.0, 40.0, 40.0)
        assert not v.g_pts_compute.disabled and len(v.visible_index) == 0  # edited: the old map hides
        assert "step=0.04" in v.g_pts_code.content
        asked = v._config()
        v._compute_points()
        assert v.result.reach_config == asked and v.result.config["settings"]["step_xyz_m"] == [0.04, 0.04, 0.04]
        assert v._fields() == v._fields_base and len(v.visible_index) > 0
    finally:
        v.stop()


def test_failure_view_hides_the_map_and_toggles_reasons(results):
    from robot_reach.failures import FAILURE_COLORS, failing_points
    from robot_reach.viewer import ReachViewer

    for code in (Code.JOINT_LIMIT, Code.FK_FAIL, Code.SINGULAR, Code.TORQUE_LIMIT):  # no reason near-white
        assert min(FAILURE_COLORS[code]) < 190
    v = ReachViewer(results)
    try:
        v.mount("ur5e")
        v.g_color.value = "failure reason"
        assert not v.overlay.visible and len(v.overlay.shown_index) == 0  # the reach map is hidden in this view
        idx, reason = failing_points(v.reach)
        assert set(v.visible_index) == set(idx)
        keys = [k for k, _h in v._legend_rows]
        assert keys and set(keys) == {Code(int(c)).name for c in np.unique(reason)}
        assert all(Code[k].failure.name in h.hint for k, h in v._legend_rows)  # hint: "SCENE_COLLISION: environment collision"
        v._legend_toggled(keys[0], False)
        assert len(v.visible_index) == len(idx) - int(np.sum(reason == int(Code[keys[0]])))
        v._legend_toggled(keys[0], True)
        v.g_holes.value = True
        assert "holes" in v.g_legend.content
        v.g_color.value = "workspace"
        assert v.overlay.visible and len(v.overlay.shown_index) > 0
    finally:
        v.stop()


def test_tool_dragger_and_ik_solutions_at_the_tool(results):
    from robot_reach.viewer import ReachViewer

    v = ReachViewer(results)
    try:
        v.mount("ur5e")
        v.g_drag.value = True
        q0 = v._jog_q()
        T = v._tool_pose(q0)
        T[:3, 3] += (0.03, -0.02, 0.01)
        q = v.tool_drag_to(T)
        assert q is not None and np.allclose(v.arm.forward(q[None])[0][0, :3, 3], T[:3, 3], atol=1e-4)
        ok = [r for r in v._jog_list if r[1] == Code.OK]
        assert np.max(np.abs(q - q0)) == min(np.max(np.abs(r[2] - q0)) for r in ok)  # nearest working solution
        assert np.allclose(v.tool_gizmo.position, T[:3, 3], atol=1e-6)
        far = np.eye(4)
        far[:3, 3] = (3.0, 0.0, 0.0)
        assert v.tool_drag_to(far) is None and "UNREACHABLE" in v.g_jog_ik_md.content and np.allclose(v.arm_q, q)
        v._jog_list = None
        v.step_jog_solution(+1)  # lists every IK solution at the tool now, starting at the arm's own
        n = len(v._jog_list)
        assert n == 8 and f"1/{n}" in v.g_jog_ik_md.content or f"/{n}" in v.g_jog_ik_md.content
        for _ in range(n):
            v.step_jog_solution(+1)
            slot, code, qq = v._jog_list[v._jog_i]
            assert code != Code.OK or np.allclose(v.arm_q, qq)
    finally:
        v.stop()


def test_joint_map_and_cartesian_view_are_linked(results):
    from robot_reach.viewer import ReachViewer
    from robot_reach.viewer_state import MapFrame

    frame = MapFrame(600, 400, (60.0, 500.0), (20.0, 350.0), (-180.0, 180.0), (-90.0, 90.0))
    px = frame.to_pixel(45.0, -30.0)
    back = frame.from_fraction(px[0] / 600, px[1] / 400)
    assert np.allclose(back, (45.0, -30.0)) and frame.to_pixel(500.0, 0.0) is None and frame.from_fraction(0.0, 0.0) is None
    v = ReachViewer(results)
    try:
        v.mount("ur5e")
        name = v.g_fig.value
        jm = v._maps_by_name[name]
        assert name in v._frames and jm.axes == (1, 2)
        # a Cartesian selection rings its (q2, q3) on the picture
        v.select_nearest((0.4, 0.0, 0.3))
        q = v.sel_answer.q
        fr = v._frames[name]
        assert v._marked[1] == tuple(round(c) for c in fr.to_pixel(*np.rad2deg(q[[1, 2]])))
        assert v._img_shown is not v._figures[name]
        # a pick on the picture poses the arm there (others at the slice's own) and marks the tool point in 3-D
        v.g_pick.value = "-60, 45"
        assert v.sel_point is None and np.allclose(np.rad2deg(v.arm_q[[1, 2]]), (-60.0, 45.0))
        assert np.allclose(np.delete(v.arm_q, [1, 2]), np.delete(jm.q0, [1, 2]))
        T, _ok = v.arm.forward(v.arm_q[None])
        assert v.pick_dot.visible and np.allclose(v.pick_dot.position, T[0, :3, 3])
    finally:
        v.stop()


def test_sampling_and_point_sets_from_the_box(results):
    from robot_reach.viewer import ReachViewer

    v = ReachViewer(results)
    try:
        v.mount("ur5e")
        s = v.sample_pose()
        assert s is not None and v.sel_point is not None and np.allclose(v.sel_answer.q, s.q[0])
        assert np.allclose(v.arm.forward(v.arm_q[None])[0][0, :3, 3], s.pose[0, :3, 3], atol=1e-4)
        v.g_box_center.value, v.g_box_size.value = (0.35, 0.0, 0.3), (0.3, 0.3, 0.3)
        v.g_smp_box.value = True
        for _ in range(5):
            s = v.sample_pose()
            assert np.all(np.abs(s.pose[0, :3, 3] - (0.35, 0.0, 0.3)) <= 0.15 + 1e-9)
        assert ".inside(Box(" in v.g_smp_code.content
        near = v.go_nearest()
        assert near is not None and "nearest checked pose" in v.g_smp_md.content
        # the box as a named point set and its centre as a point (with_points), each with a checkbox
        v.g_box_step.value = 150.0
        v.g_set_name.value = "box_a"
        v._add_set("Add box set")
        assert "box_a" in v.result.points and "box_a" in v.g_sets and v.results["ur5e"] is v.result
        v.g_set_name.value = "poi_a"
        v._add_set("Add point")
        assert v.result.points["poi_a"].n_positions == 1 and v.sel_layer == "poi_a" and v.sel_point == 0
        assert "poi_a" in v.g_smp_set.options
    finally:
        v.stop()


def test_cut_and_arm_switching(results):
    from robot_reach.viewer import ReachViewer

    v = ReachViewer(results)
    try:
        v.mount("ur5e")
        full = len(v.visible_index)
        v.g_cut.value = "y"
        v._cut_changed()
        assert 0 < len(v.visible_index) < full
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
