"""A workspace level whose orientations were never tested is "not tested", never promoted into.

WHY (spike, docs/proposals/api-layout-2026-12-06.md §6): graspnet's 64 Fibonacci views x 6 rolls hold no
orientation exactly along the approach. `levels()` nested hemisphere points up to "top-down" and reported 115 of
117 belt points top-down with zero top-down orientations tested. The first test is written against what existed on
main @ ec659fe (an OrientationSet built from rotations by hand), so it was red there.
"""

from __future__ import annotations

import numpy as np

import robot_reach as rr
from robot_reach.generators import frames, orientations, points
from robot_reach.robots import ur5e


def belt():
    belt_pose = frames.pose(frames.rotations_about_axis(2, np.deg2rad(30.0)), (0.45, 0.10, 0.05))
    return points.posed(points.box_lattice((0.40, 0.60, 0.0), 0.10), belt_pose)


def fibonacci_rotations():
    return frames.frames_from_axis(-orientations.fibonacci_directions(64, "graspnet"), orientations.rolls(6))


def test_fibonacci_set_never_claims_top_down():
    rotations = fibonacci_rotations()
    tilt, roll = orientations.tilt_and_roll(rotations, (0.0, 0.0, -1.0))
    oriented = rr.OrientationSet(R=rotations, tilt=tilt, roll=roll, approach=np.array([0.0, 0.0, -1.0]))
    assert not oriented.four_dof.any()  # no orientation is straight down
    m = rr.reach_map(ur5e(), belt(), oriented)
    levels = m.levels()
    assert m.workspace("reachable").all()
    assert not np.any(levels >= 4), "a level was claimed with none of its orientations tested"
    assert not m.workspace("four_dof").any()


def test_from_rotations_names_the_subsets_and_reports_untested_levels():
    oriented = rr.OrientationSet.from_rotations(fibonacci_rotations())
    assert not oriented.tested("top_down") and oriented.tested("hemisphere")
    m = rr.reach_map(ur5e(), belt(), oriented)
    assert m.untested_levels() == (4, 5, 6)
    assert set(np.unique(m.levels())) <= {0, 3}
    assert np.all(np.isnan(m.score("four_dof")))


def test_adding_the_exact_approach_makes_top_down_tested_again():
    directions = np.vstack([[0.0, 0.0, -1.0], -orientations.fibonacci_directions(64, "graspnet")])
    oriented = rr.OrientationSet.from_rotations(frames.frames_from_axis(directions, orientations.rolls(6)))
    assert int(oriented.top_down.sum()) == 6
    m = rr.reach_map(ur5e(), belt(), oriented)
    assert m.untested_levels() == ()
    assert np.any(m.levels() >= 4)


def test_default_set_levels_unchanged_and_custom_subsets_round_trip(tmp_path):
    default = rr.OrientationSet.sample()
    assert default.subsets is None and default.tested("top_down") and int(default.top_down.sum()) == 6
    assert np.array_equal(rr.OrientationSet.from_rotations(default.R).top_down, default.top_down)
    custom = rr.OrientationSet.from_rotations(default.R, subsets={"top_down": np.zeros(len(default), bool)})
    m = rr.reach_map(ur5e(), belt()[:4], custom)
    assert m.untested_levels() == (4, 5, 6)
    again = rr.ReachMap.load(m.save(tmp_path / "custom"))
    assert again.untested_levels() == (4, 5, 6)
    assert np.array_equal(again.levels(), m.levels())


def test_workspace_regions_follow_the_named_subsets():
    oriented = rr.OrientationSet.from_rotations(fibonacci_rotations())
    m = rr.reach_map(ur5e(), belt(), oriented)
    ws = rr.ReachableWorkspace.from_reach_map(m, voxel_size=0.1)
    assert len(ws.top_down) == 0  # not tested: no member, nothing to sample
    assert len(ws.reachable) == m.n_positions
