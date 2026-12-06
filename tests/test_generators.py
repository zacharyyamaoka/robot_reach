"""`robot_reach.generators` is robot_geometry_utils (moved there 2026-12-06), and routing every caller through it
changed no number (golden values frozen from main @ ec659fe by tests/fixtures/golden/build_golden.py, before the move).

robot_geometry_utils' own tests hold its purity ruler and the generator rows; this file keeps the rows that go through
robot_reach (OrientationSet re-export, sampling, fit_grid on real arms, the viewer's helpers). The placement and
tool-down rows moved with those modules (robot_placement tests/test_agreements.py, robot_ready_pose tests/test_golden.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import robot_geometry_utils
import robot_reach as rr
from robot_reach import generators, sampling, urdf, viewer
from robot_reach.generators import frames, orientations, points
from robot_reach.robots import rr as rr_arm
from robot_reach.robots import shoulder3, ur5e

GOLDEN = Path(__file__).parent / "fixtures" / "golden" / "generators_golden.npz"


@pytest.fixture(scope="module")
def golden():
    with np.load(GOLDEN, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def test_robot_reach_generators_is_robot_geometry_utils():
    """One copy: the shim re-exports the package's modules and both types."""
    assert generators.frames is robot_geometry_utils.frames and generators.points is robot_geometry_utils.points
    assert rr.OrientationSet is robot_geometry_utils.OrientationSet and rr.PositionSet is robot_geometry_utils.PositionSet
    from robot_reach.generators.orientations import tilt_rings  # the submodule path still resolves

    assert tilt_rings is robot_geometry_utils.orientations.tilt_rings


def test_orientation_sets_are_bit_identical(golden):
    for i, (approach, tilt_step, n_rolls, max_tilt) in enumerate([((0, 0, -1), 45.0, 6, 180.0), ((1.0, 1.0, -1.0), 30.0, 8, 120.0),
                                                                  ((1, 0, 0), 15.0, 12, 90.0)]):
        s = rr.OrientationSet.sample(approach=approach, tilt_step_deg=tilt_step, n_rolls=n_rolls, max_tilt_deg=max_tilt)
        assert np.array_equal(s.R, golden[f"orient{i}_R"])
        assert np.array_equal(s.tilt, golden[f"orient{i}_tilt"])
        assert np.array_equal(s.roll, golden[f"orient{i}_roll"])


def test_lattices_and_fitted_grids_are_bit_identical(golden):
    assert np.array_equal(sampling.Box((0.5, 0, 0.2), (0.4, 0.6, 0.2)).grid(0.05), golden["box0"])
    assert np.array_equal(sampling.Box((0, 0, 0), (0.33, 0.0, 0.1)).grid(0.04), golden["box1"])
    for name, arm in (("ur5e", ur5e()), ("shoulder3", shoulder3()), ("rr", rr_arm())):
        cloud = sampling.fk_cloud(arm, 20_000).points
        step = float(np.max(np.ptp(cloud, axis=0))) / 18
        positions, shape, _ = sampling.fit_grid(cloud, step)
        assert np.array_equal(positions, golden[f"fit_{name}"]), name
        assert shape.kind == str(golden[f"fit_{name}_kind"])
        assert shape.contains(cloud).all()


def test_frames_and_helpers_are_bit_identical(golden):
    assert np.array_equal(sampling._sphere_directions(98), golden["sphere98"])
    assert np.array_equal(viewer.box_positions((0.5, 0.1, 0.2), (0.3, 0.2, 0.1), (10.0, -20.0, 35.0), 0.05), golden["box_positions"])
    assert np.array_equal(viewer.box_orientations(viewer.rpy_matrix((10.0, -20.0, 35.0)), 90.0, 30.0, 45.0).R, golden["box_orientations_R"])
    assert np.array_equal(viewer.rpy_matrix((10.0, -20.0, 35.0)), golden["rpy_matrix"])
    assert np.array_equal(urdf.rpy_matrix(*np.deg2rad((10.0, -20.0, 35.0))), golden["rpy_matrix"])  # urdf.py keeps its copy: stdlib + numpy only (test_urdf)
    assert np.array_equal(viewer.matrix_rpy(golden["rpy_matrix"]), golden["matrix_rpy"])
    assert np.array_equal(viewer.wxyz_matrix((0.9, 0.1, -0.3, 0.2)), golden["wxyz_matrix"])


def test_graspnet_views_are_two_arguments_not_a_copy():
    """graspnetAPI's `generate_views` / `viewpoint_params_to_matrix`, transcribed as an oracle."""
    n = 300
    index = np.arange(n, dtype=np.float32)
    z = (2 * index + 1) / n - 1
    phi = (np.sqrt(5) - 1) / 2
    views = np.stack([np.sqrt(1 - z**2) * np.cos(2 * index * np.pi * phi), np.sqrt(1 - z**2) * np.sin(2 * index * np.pi * phi), z], axis=1)
    assert np.array_equal(orientations.fibonacci_directions(n, "graspnet"), views)

    def oracle(towards, angle):
        axis_x = towards
        axis_y = np.array([-axis_x[1], axis_x[0], 0])
        if np.linalg.norm(axis_y) == 0:
            axis_y = np.array([0, 1, 0])
        axis_x, axis_y = axis_x / np.linalg.norm(axis_x), axis_y / np.linalg.norm(axis_y)
        turn = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
        return np.c_[axis_x, np.c_[axis_y, np.cross(axis_x, axis_y)]].dot(turn)

    expected = np.stack([oracle(-v, a) for v in views[:40] for a in np.arange(12) * np.pi / 12])
    assert np.allclose(orientations.view_rotations(300, 12)[: 40 * 12], expected, atol=1e-12, rtol=0)


def test_plane_basis_never_divides_by_zero():
    rng = np.random.default_rng(1)
    for normal in np.vstack([np.eye(3), -np.eye(3), rng.normal(size=(200, 3))]):
        u, v = frames.plane_basis(normal)
        n = normal / np.linalg.norm(normal)
        assert np.all(np.isfinite(u)) and abs(u @ v) < 1e-12 and np.allclose(np.cross(u, v), n, atol=1e-12)


def test_tilt_and_roll_read_back_from_rotations():
    s = rr.OrientationSet.sample()
    tilt, roll = orientations.tilt_and_roll(s.R, s.approach)
    assert np.allclose(tilt, s.tilt, atol=1e-9)
    assert np.allclose(np.angle(np.exp(1j * (roll - s.roll))), 0.0, atol=1e-9)


def test_generators_feed_the_engine_unchanged():
    belt = points.posed(points.box_lattice((0.2, 0.2, 0.0), 0.1), frames.pose(np.eye(3), (0.45, 0.0, 0.05)))
    m = rr.reach_map(ur5e(), belt, rr.OrientationSet.sample())
    assert m.n_positions == len(belt) and m.workspace("reachable").all()
