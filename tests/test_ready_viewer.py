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
