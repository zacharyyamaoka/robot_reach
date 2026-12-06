"""Frames from one axis, rotations about an axis, angles between directions. Pure numpy.

One function replaces five hand-rolled copies in robot_reach (`orientations._frame_from_z`, `ready.tool_down`,
`ready.Workspace.axes`, `placement.rpy_matrices`' yaw-only use, `five_bar_pan.rx/ry`), v1's
`get_rotation_matrix_from_z` / `orthogonal_vector`, bam grasping's `_plane_basis`, and graspnet's
`viewpoint_params_to_matrix`. They differ in only two choices, which are arguments here:

- `approach_column`: which column of the rotation carries the given axis (robot_reach / v1: 2, the tool +Z;
  graspnet: 0, the gripper's approach +X).
- `side`: how the second axis is picked when only one is given. "x_unless_parallel" is robot_reach's rule
  (world x, or world y when the axis is within ~26 deg of x); "world_z_cross" is graspnet's (world z x axis, or
  world y when the axis is vertical). Both are deterministic; neither divides by zero (bam grasping's
  `_plane_basis` does, for a normal along camera y).
"""

from __future__ import annotations

import numpy as np

SIDES = ("x_unless_parallel", "world_z_cross")


def unit(vectors) -> np.ndarray:
    """(..., 3) -> (..., 3) unit vectors (a new array)."""
    vectors = np.asarray(vectors, float)
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def side_vectors(axes: np.ndarray, side: str = "x_unless_parallel") -> np.ndarray:
    """(N, 3) unit axes -> (N, 3) a helper direction not parallel to each (not yet orthogonalised)."""
    if side == "x_unless_parallel":
        return np.where(np.abs(axes[:, [0]]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    if side == "world_z_cross":
        helper = np.stack([-axes[:, 1], axes[:, 0], np.zeros(len(axes))], axis=-1)
        vertical = np.linalg.norm(helper, axis=-1) == 0
        return np.where(vertical[:, None], [[0.0, 1.0, 0.0]], helper)
    raise ValueError(f"side must be one of {SIDES}, got {side!r}")


def rotations_about_axis(axis_column: int, angles) -> np.ndarray:
    """(K,) angles (rad) -> (K, 3, 3) rotations about the local x (0), y (1) or z (2) axis."""
    angles = np.asarray(angles, float)
    cos, sin = np.cos(angles), np.sin(angles)
    first, second = [(1, 2), (2, 0), (0, 1)][axis_column]
    rotations = np.zeros(np.shape(angles) + (3, 3))
    rotations[..., axis_column, axis_column] = 1.0
    rotations[..., first, first], rotations[..., first, second] = cos, -sin
    rotations[..., second, first], rotations[..., second, second] = sin, cos
    return rotations


def rodrigues(axes, angles) -> np.ndarray:
    """(N, 3) axes (any length), (N,) angles (rad) -> (N, 3, 3): rotation about each world axis."""
    axes = unit(np.atleast_2d(axes))
    angles = np.broadcast_to(np.asarray(angles, float), (len(axes),))
    cross = np.zeros((len(axes), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -axes[:, 2], axes[:, 1], -axes[:, 0]
    cross = cross - np.swapaxes(cross, 1, 2)
    sin, cos = np.sin(angles)[:, None, None], np.cos(angles)[:, None, None]
    return np.eye(3) + sin * cross + (1 - cos) * (cross @ cross)


def frames_from_axis(axes, rolls=None, *, approach_column: int = 2, side: str = "x_unless_parallel") -> np.ndarray:
    """(D, 3) directions [, (R,) rolls rad] -> (D * R, 3, 3) right-handed rotations whose column
    `approach_column` is each direction, turned by each roll about that same column. Direction-major order
    (all rolls of direction 0, then direction 1, ...), as robot_reach's `OrientationSet` stores them."""
    axes = unit(np.atleast_2d(axes))
    helper = side_vectors(axes, side)
    second = helper - np.sum(helper * axes, axis=-1, keepdims=True) * axes
    second = second / np.linalg.norm(second, axis=-1, keepdims=True)
    third = np.cross(axes, second)
    # columns laid out so that column `approach_column` is the axis and the frame is right-handed
    columns = {2: (second, third, axes), 0: (axes, second, third), 1: (third, axes, second)}[approach_column]
    frames = np.stack(columns, axis=-1)
    if rolls is None:
        return frames
    turned = frames[:, None] @ rotations_about_axis(approach_column, rolls)[None]
    return turned.reshape(-1, 3, 3)


def angle_to(vectors, target) -> np.ndarray:
    """(N, 3) directions, (3,) target -> (N,) angle between each and the target, rad."""
    cos = unit(vectors) @ unit(np.asarray(target, float))
    return np.arccos(np.clip(cos, -1.0, 1.0))


def plane_basis(normal, side: str = "x_unless_parallel") -> tuple[np.ndarray, np.ndarray]:
    """(3,) normal -> two unit in-plane axes (u, v) with u x v = normal. bam grasping's `_plane_basis`, safe for
    every normal."""
    frame = frames_from_axis(np.asarray(normal, float)[None], side=side)[0]
    return frame[:, 0], frame[:, 1]


def pose(rotation, position) -> np.ndarray:
    """(3, 3), (3,) -> (4, 4)."""
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = position
    return out


def poses(rotations, positions) -> np.ndarray:
    """(N, 3, 3), (N, 3) -> (N, 4, 4); pair them yourself (np.repeat / np.tile) for a cross product."""
    rotations, positions = np.asarray(rotations, float), np.asarray(positions, float)
    out = np.zeros((len(positions), 4, 4))
    out[:, :3, :3], out[:, :3, 3], out[:, 3, 3] = rotations, positions, 1.0
    return out
