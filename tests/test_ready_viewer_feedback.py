"""Specs holding what Zach liked in the ready viewer (2026-12-05 feedback) so a refactor keeps it.

- "I really like how you can switch what you are coloring by": the Colour by dropdown offers the score and every
  metric, and switching it recolours the shown candidates by that metric (stretched over what is shown).
- "I like how you also filtered out the candidates that just simply don't work": failed poses are never drawn as
  candidates; they appear only as their own grey cloud when the "Failed candidates" box is ticked (off by default).
"""

import pytest

pytest.importorskip("viser")
from robot_reach import ready as R  # noqa: E402

examples = pytest.importorskip("robot_reach.examples")


@pytest.fixture(scope="module")
def ur5e():
    import numpy as np

    try:
        arm, zone, camera = examples.ready_example()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    Q, src = R.candidates(arm, zone, joint_samples=300, hand_step=0.12)
    return arm, R.measure(arm, zone, camera, Q, src), np


@pytest.fixture
def viewer(ur5e):
    from robot_reach.ready_viewer import ReadyViewer

    arm, table, _ = ur5e
    v = ReadyViewer(arm, table, port=0, debounce_s=0, render_camera=False)
    yield v
    v.server.stop()


def test_colour_by_switches_metric_and_restretches(viewer, ur5e):
    np = ur5e[2]
    v = viewer
    options = list(v.g_color.options)
    assert options[0] == "Score" or "score" in options[0].lower()
    assert all(R.LABELS[m] in options for m in R.METRICS)  # every metric is a colour choice
    shown = v.shown_rows()
    v._draw_candidates()
    assert v.colour_range == pytest.approx((np.nanmin(v.scores.total[shown]), np.nanmax(v.scores.total[shown])))
    for m in ("occlusion", "energy"):
        v.g_color.value = R.LABELS[m]
        v._draw_candidates()
        vals = 1.0 - v.scores.cost[m][shown]
        vals = vals[np.isfinite(vals)]
        assert v.colour_range == pytest.approx((vals.min(), vals.max()) if vals.max() > vals.min() else (vals.min(), vals.min() + 1e-9))


def test_failed_candidates_filtered_out_unless_asked(viewer, ur5e):
    np = ur5e[2]
    v = viewer
    sc = v.scores
    assert (~sc.passed).any(), "the example must have failing poses for this spec to mean anything"
    v.g_range.value = (1, len(sc.order))  # every passing rank shown
    shown = v.shown_rows()
    assert sc.passed[shown].all()  # a failed pose is never a coloured candidate
    assert len(shown) == int(sc.passed.sum())
    assert v.g_failed.value is False  # hidden by default
    v.g_failed.value = True
    v._draw_candidates()  # draws the separate grey cloud; must not raise
    assert sc.passed[v.shown_rows()].all()
