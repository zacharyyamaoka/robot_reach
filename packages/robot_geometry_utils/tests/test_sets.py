"""The two typed inputs: `OrientationSet` carries its down direction and masks; `PositionSet` is named positions."""

from __future__ import annotations

import numpy as np
import pytest

from robot_geometry_utils import OrientationSet, PositionSet, frames, orientations


def test_default_set_masks_are_computed_once_and_read_only():
    s = OrientationSet.sample()
    assert len(s) == 132 and s.masks["top_down"].sum() == 6 and s.masks["hemisphere"].sum() == 90 and s.masks["dexterous"].all()
    assert np.array_equal(s.down, (0.0, 0.0, -1.0))
    with pytest.raises(ValueError):
        s.masks["top_down"][0] = False
    assert s.tested("top_down") and s.four_dof is not None


def test_a_fibonacci_set_has_no_top_down_never_a_promoted_one():
    rotations = frames.frames_from_axis(-orientations.fibonacci_directions(64, "graspnet"), orientations.rolls(6))
    s = OrientationSet.from_rotations(rotations)
    assert not s.tested("top_down") and s.tested("hemisphere")
    with_down = OrientationSet.from_rotations(np.concatenate([frames.frames_from_axis(np.array([[0.0, 0.0, -1.0]]), orientations.rolls(6)), rotations]))
    assert with_down.top_down.sum() == 6


def test_down_and_approach_are_one_direction():
    assert np.array_equal(OrientationSet.sample(down=(1, 0, 0)).down, (1.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        OrientationSet.sample(approach=(0, 0, -1), down=(1, 0, 0))
    with pytest.raises(ValueError):
        OrientationSet.from_rotations(np.eye(3)[None], subsets={"sideways": np.ones(1, bool)})


def test_describe_and_resolution_read_back_the_set():
    s = OrientationSet.sample()
    assert s.describe() == "approach -z: tilt 0…180° from it in 45° rings (22 directions) × roll 0…300° every 60° (6 rolls) = 132 orientations"
    assert s.to_json()["subset_sizes"] == {"top_down": 6, "hemisphere": 90, "dexterous": 132}


def test_a_position_set_is_named_finite_positions():
    s = PositionSet("pick/01", [0.1, 0.2, 0.3], {"generator": "point"})
    assert s.positions.shape == (1, 3) and len(s) == 1 and s.kind == "points" and s.step is None
    assert PositionSet("belt", np.zeros((4, 3)), {"step_m": [0.01, 0.02, 0.03]}).step == 0.01
    for bad in ("", "../x", ".hidden", " padded", "a/ b"):
        with pytest.raises(ValueError):
            PositionSet(bad, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        PositionSet("nan", [np.nan, 0.0, 0.0])
