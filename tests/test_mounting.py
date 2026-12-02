"""robot_reach.mounting: the mounting-height sweep over a planar arm's map (the toy five-bar, hung over a belt)."""

import numpy as np
import pytest

from robot_reach.mounting import Belt, PlaneMap, best, plane_map_from_arm, score_depth, sweep, workspace_centre
from robot_reach.robots import five_bar


@pytest.fixture(scope="module")
def plane():
    return plane_map_from_arm(five_bar(), np.arange(-0.45, 0.4501, 0.005), np.arange(-0.55, 0.0501, 0.005), hanging=True)


def test_map_is_symmetric_and_centred(plane):
    assert plane.ok.any() and plane.skeleton is not None
    assert abs(workspace_centre(plane)) < 0.01  # the symmetric five-bar's workspace is centred on its motors
    assert np.all((plane.layers["dexterity"] >= 0) & (plane.layers["dexterity"] <= 1))


def test_best_depth_covers_the_belt_and_beats_the_edges(plane):
    belt = Belt(width=0.30, item_height=0.05, centre=0.0)
    scores = sweep(plane, belt)
    top = best(scores)
    assert top.coverage == 1.0 and top.covered_width == pytest.approx(0.30)
    # too shallow or too deep loses coverage; a covered but worse depth has a smaller worst margin
    assert score_depth(plane, belt, 0.05).coverage < 1.0
    assert score_depth(plane, belt, 0.48).coverage < 1.0
    assert all(s.worst <= top.worst + 1e-12 for s in scores if s.coverage == 1.0)


def test_off_centre_belt_is_worse(plane):
    centred = best(sweep(plane, Belt(width=0.30, centre=0.0)))
    shifted = best(sweep(plane, Belt(width=0.30, centre=0.15)))
    assert shifted.key() < centred.key()


def test_save_load_round_trip(plane, tmp_path):
    path = plane.save(tmp_path / "toy.plane.npz")
    back = PlaneMap.load(path)
    assert np.array_equal(back.ok, plane.ok) and back.layer_names == plane.layer_names
    belt = Belt(width=0.30)
    assert score_depth(back, belt, 0.33) == score_depth(plane, belt, 0.33)


def test_viewer_builds(plane):
    pytest.importorskip("viser")
    from robot_reach.mounting_viewer import MountingViewer

    viewer = MountingViewer(plane, port=0)
    try:
        assert viewer.best.coverage > 0
        viewer.g_width.value = 250  # re-sweeps
        assert viewer.belt.width == pytest.approx(0.25)
    finally:
        viewer.server.stop()
