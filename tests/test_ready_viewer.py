"""The ready viewer builds, re-scores on a weight change and moves the arm (no browser: see headless-viser for that)."""

import pytest

pytest.importorskip("viser")
from robot_reach import ready as R  # noqa: E402

examples = pytest.importorskip("robot_reach.examples")


def test_viewer_follows_weights():
    from robot_reach.ready_viewer import ReadyViewer

    try:
        arm, zone, camera = examples.ready_example()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    Q, src = R.candidates(arm, zone, joint_samples=300, hand_step=0.12)
    table = R.measure(arm, zone, camera, Q, src)
    v = ReadyViewer(arm, table, port=0)
    try:
        ready = v.current()
        v.set_weights(R.REST)
        rest = v.current()
        assert ready != rest
        assert "Score" in v.g_score.content and "rank 1" in v.g_score.content
        assert len(v.item_values["time_s"]) == 16
        v.set_weights(R.READY, item_height=0.2)
        assert table.low_over[v.current()] - 0.2 >= 0
    finally:
        v.server.stop()


def test_viewer_presets_compare_and_spec(tmp_path):
    """An arm's own use cases replace ready / rest; a labelled row ("named:x") is offered as a ghost and scored under the same weights;
    a file.py:func spec hands the CLI a ReadyStudy."""
    import dataclasses

    import numpy as np

    from robot_reach.ready_viewer import ReadyStudy, ReadyViewer, labelled_rows, load_study

    try:
        arm, zone, camera = examples.ready_example()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    Q, src = R.candidates(arm, zone, joint_samples=300, hand_step=0.12)
    home = [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
    Q = np.vstack([Q, [home]])
    table = R.measure(arm, zone, camera, Q, [*src, "named:home"])
    assert labelled_rows(table) == [len(Q) - 1]
    presets = {"look": {"occlusion": 1.0}, "wait": {"energy": 1.0}}
    v = ReadyViewer(arm, table, presets=presets, preset_hints={"look": "out of the camera"}, port=0)
    try:
        assert v.g_preset.value == "look" and set(v.g_preset.options) == {"look", "wait", "custom"}
        look = v.current()
        v.set_preset("wait")
        assert v.current() != look and v.weights == presets["wait"]
        assert "look" in v.g_presets.content and "wait" in v.g_presets.content
        v.set_compare("named:home")
        assert v.compare_row == len(Q) - 1
        assert any(h.visible for _, h in v.h_ghost)
        assert "the named pose home" in v.g_compare_html.content
        v.set_compare(None)
        assert not any(h.visible for _, h in v.h_ghost)
    finally:
        v.server.stop()
    spec = tmp_path / "study.py"
    path = tmp_path / "t.ready.npz"
    table.save(path)
    spec.write_text("from robot_reach import examples\nfrom robot_reach.ready import PoseTable\nfrom robot_reach.ready_viewer import ReadyStudy\n"
                    f"def study():\n    arm, _, _ = examples.ready_example()\n    return ReadyStudy(arm=arm, table=PoseTable.load({str(path)!r}), presets={presets!r})\n")
    st = load_study(f"{spec}:study")
    assert isinstance(st, ReadyStudy) and list(st.presets) == ["look", "wait"] and len(st.table) == len(table)


@pytest.fixture(scope="module")
def ur5e():
    import numpy as np

    try:
        arm, zone, camera = examples.ready_example()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    Q, src = R.candidates(arm, zone, joint_samples=300, hand_step=0.12)
    return arm, R.measure(arm, zone, camera, Q, src), np


def test_viewer_range_colour_scene_and_explainer(ur5e):
    """Ranks 1..100 shown by default, the colour stretched over exactly those; a scene edit re-scores reach at once and flags the
    measured numbers stale until re-measured; the explainer counts what was sampled and what failed."""
    import dataclasses

    from robot_reach.ready_viewer import ReadyViewer

    arm, table, np = ur5e
    v = ReadyViewer(arm, table, port=0, debounce_s=0, render_camera=False)
    try:
        shown = v.shown_rows()
        assert len(shown) == min(100, len(v.scores.order)) and shown[0] == v.scores.order[0]
        assert v.colour_range == pytest.approx((np.nanmin(v.scores.total[shown]), np.nanmax(v.scores.total[shown])))
        v.g_range.value = (5, 20)
        v._draw_candidates()
        assert list(v.shown_rows()) == list(v.scores.order[4:20])
        assert f"{len(table)} joint configurations" in v.g_how.content and "fail" in v.g_how.content
        before = v.scores.raw["reach"][v.scores.order[0]]
        z2 = dataclasses.replace(v.zone, centre=(v.zone.centre[0] + 0.15, v.zone.centre[1], v.zone.centre[2]))
        v.set_scene(zone=z2)
        assert v.scene_changed and "Re-measure" in v.g_stale.content
        assert v.scores.raw["reach"][v.scores.order[0]] != pytest.approx(before)
        v.remeasure()
        assert not v.scene_changed and v.g_stale.content == "" and v.table.zone == z2
        v.g_items.value = False
        v._draw_items()
    finally:
        v.server.stop()


def test_camera_view_hides_the_belt_under_the_arm(ur5e):
    from robot_reach.camera_view import CameraRenderer, project

    arm, table, np = ur5e
    zone, cam = table.zone, table.camera
    (W, H, *_), assumed = cam.pinhole()
    assert assumed  # the example states no intrinsics
    F = cam.frame(zone.centre)
    assert np.allclose(F.T @ F, np.eye(3), atol=1e-9) and np.linalg.det(F) == pytest.approx(1.0)
    u, v = project(cam, np.asarray(zone.centre)[None])[0]
    assert abs(u - W / 2) < 2 and abs(v - H / 2) < 2  # looking straight down at the belt's centre
    r = CameraRenderer(arm)
    over = table.q[R.score(table, R.READY).best]  # the hand over the belt
    away = np.array([np.pi, -1.57, 0.0, -1.57, 0.0, 0.0])  # turned round, reaching away from the belt
    a, b = r.render(cam, over, zone), r.render(cam, away, zone)
    assert a.rgb.shape == (H, W, 3) and a.mask.shape == (H, W)
    assert a.hidden_fraction > 0.01 and b.hidden_fraction < a.hidden_fraction
    assert (a.mask >= 0).sum() > 0.05 * W * H  # the belt is in view


def test_ready_poses_description_in_named_poses_out(ur5e, tmp_path):
    from robot_msgs.manipulation import NamedPose

    arm, table, np = ur5e
    poses = R.ready_poses(arm, table.zone, table=table)
    assert set(poses) == set(R.PRESETS)
    for name, p in poses.items():
        assert isinstance(p, NamedPose) and p.name == name and tuple(p.joint_names) == tuple(arm.joint_names)
        assert "score" in p.why
    ws = R.Workspace(centre=(0.5, 0.0, 0.0), length=0.4, width=0.3, items=(R.Item(0.05, 0.0, (0.05, 0.05, 0.12), "bottle"),))
    assert ws.item_height == pytest.approx(0.12) and ws.as_box()["size"] == (0.3, 0.4, 0.12)
    import dataclasses

    t2 = dataclasses.replace(table, zone=ws, camera=dataclasses.replace(table.camera, rotation=tuple(map(tuple, np.eye(3))), width=640, height=480,
                                                                         fx=500.0, fy=500.0, cx=320.0, cy=240.0))
    back = R.PoseTable.load(t2.save(tmp_path / "t.ready.npz"))
    assert back.zone == ws and back.camera.pinhole() == ((640, 480, 500.0, 500.0, 320.0, 240.0), False)
