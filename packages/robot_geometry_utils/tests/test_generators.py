"""Golden numbers: the generators give, to the bit, what robot_reach computed before they moved here (frozen from
robot_reach main @ ec659fe by its tests/fixtures/golden/build_golden.py; the same .npz, copied). The fitted-grid and
viewer rows of that file need an arm or robot_reach's wrappers, so robot_reach's own tests keep checking them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robot_geometry_utils import OrientationSet, frames, orientations, points

GOLDEN = Path(__file__).parent / "fixtures" / "generators_golden.npz"


@pytest.fixture(scope="module")
def golden():
    with np.load(GOLDEN, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def test_orientation_sets_are_bit_identical(golden):
    for i, (approach, tilt_step, n_rolls, max_tilt) in enumerate([((0, 0, -1), 45.0, 6, 180.0), ((1.0, 1.0, -1.0), 30.0, 8, 120.0),
                                                                  ((1, 0, 0), 15.0, 12, 90.0)]):
        s = OrientationSet.sample(approach=approach, tilt_step_deg=tilt_step, n_rolls=n_rolls, max_tilt_deg=max_tilt)
        assert np.array_equal(s.R, golden[f"orient{i}_R"])
        assert np.array_equal(s.tilt, golden[f"orient{i}_tilt"])
        assert np.array_equal(s.roll, golden[f"orient{i}_roll"])


def test_box_lattices_are_bit_identical(golden):
    assert np.array_equal(points.box_lattice((0.4, 0.6, 0.2), 0.05, (0.5, 0, 0.2)), golden["box0"])
    assert np.array_equal(points.box_lattice((0.33, 0.0, 0.1), 0.04, (0, 0, 0)), golden["box1"])


def test_fibonacci_sphere_is_bit_identical(golden):
    assert np.array_equal(orientations.fibonacci_directions(98), golden["sphere98"])
    # robot_reach's placement kept its own copy, which had drifted by 2e-14; this is the one copy now
    assert np.allclose(orientations.fibonacci_directions(64), golden["placement_sphere64"], atol=1e-12, rtol=0)


def test_tool_down_frames_are_bit_identical(golden):
    """robot_ready_pose's `tool_down` is `frames_from_axis` straight down, rolled -yaw (its +z points down), then `poses`."""
    grid = points.box_lattice((0.4, 0.6, 0.0), 0.1, (0.5, 0.0, 0.1))
    for yaw in (0.0, 90.0, 37.0):
        down = frames.frames_from_axis([(0.0, 0.0, -1.0)], [-np.deg2rad(yaw)])
        assert np.array_equal(frames.poses(np.repeat(down, len(grid), axis=0), grid), golden[f"tool_down_{yaw:g}"]), yaw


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
    s = OrientationSet.sample()
    tilt, roll = orientations.tilt_and_roll(s.R, s.approach)
    assert np.allclose(tilt, s.tilt, atol=1e-9)
    assert np.allclose(np.angle(np.exp(1j * (roll - s.roll))), 0.0, atol=1e-9)
