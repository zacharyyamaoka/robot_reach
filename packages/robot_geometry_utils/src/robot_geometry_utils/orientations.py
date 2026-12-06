"""Orientation generators: directions on the sphere, rolls about an axis, and masks. Pure numpy.

Directions -> `frames.frames_from_axis(directions, rolls)` -> rotations. Every generator returns plain arrays;
`sets.OrientationSet` wraps them (a reach analysis' levels need its top-down / hemisphere masks), bam grasping its anchor table.

| here                     | robot_reach today                         | v1 bam_reach                          | graspnetAPI                    |
|--------------------------|-------------------------------------------|---------------------------------------|--------------------------------|
| `tilt_rings`             | inside `OrientationSet.sample`            | `generate_deviation_vectors`          | -                              |
| `rolls`                  | inside `OrientationSet.sample`            | `generate_orthonormal_vectors`        | the `angle` loop               |
| `fibonacci_directions`   | `sampling._sphere_directions`, `placement._sphere_directions` | -                 | `generate_views`               |
| `within_angle`           | `OrientationSet.hemisphere` (a tilt test) | `mask_R_list_by_angle`, `mask_vectors_by_angle` | -                    |
| `tilt_and_roll`          | (the stored `tilt`, `roll` fields)        | -                                     | -                              |
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .frames import frames_from_axis, unit

GOLDEN_GRASPNET = (np.sqrt(5) - 1) / 2  # graspnet's phi: 2*pi*phi turn per view


class Directions(NamedTuple):
    directions: np.ndarray  # (D, 3) unit
    tilt: np.ndarray  # (D,) angle from the approach, rad


def tilt_rings(approach=(0.0, 0.0, -1.0), tilt_step_deg: float = 45.0, max_tilt_deg: float = 180.0) -> Directions:
    """Rings of constant angle from `approach`, every `tilt_step_deg`, out to `max_tilt_deg`; about
    2*pi*sin(tilt)/step directions per ring (at least 3), exactly one at each pole. Ring 0 IS the approach, so
    "top-down at every roll" is an exact subset, never a nearest-neighbour guess.

    Same directions, same order, as robot_reach's `OrientationSet.sample` (checked to the bit by tests/test_generators.py against numbers frozen before the move)."""
    approach = unit(np.asarray(approach, float))
    base = frames_from_axis(approach[None])[0]
    tilts = np.deg2rad(np.arange(0.0, max_tilt_deg + 1e-9, tilt_step_deg))
    directions, tilt_of = [], []
    for tilt in tilts:
        # WHY ~ sin(tilt) azimuths: roughly even spacing over the sphere; poles get exactly one.
        n_azimuths = 1 if np.sin(tilt) < 1e-9 else max(3, int(round(2 * np.pi * np.sin(tilt) / np.deg2rad(tilt_step_deg))))
        for k in range(n_azimuths):
            azimuth = 2 * np.pi * k / n_azimuths
            local = np.array([np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth), np.cos(tilt)])
            directions.append(base @ local)
            tilt_of.append(tilt)
    directions = np.asarray(directions)
    directions[0] = approach  # exactly the approach (base @ (0, 0, 1) can differ in the last bit)
    return Directions(directions, np.asarray(tilt_of))


def rolls(n: int) -> np.ndarray:
    """(n,) evenly spaced rolls over one turn, starting at 0, rad."""
    return 2 * np.pi * np.arange(n) / n


def rolls_every(step_deg: float, max_deg: float = 360.0) -> np.ndarray:
    """Rolls every `step_deg` from 0 below `max_deg` (v1's `generate_orthonormal_vectors(angle_step, max_steps)`)."""
    return np.deg2rad(np.arange(0.0, max_deg - 1e-9, step_deg))


def fibonacci_directions(n: int, convention: str = "robot_reach") -> np.ndarray:
    """(n, 3) unit directions spread evenly over the sphere (a Fibonacci lattice).

    convention "robot_reach": `sampling._sphere_directions` / `placement._sphere_directions` (z from +1 down).
    convention "graspnet":    graspnetAPI `generate_views(n)` exactly (z from -1 up, float32 index as there)."""
    if convention == "robot_reach":
        index = np.arange(n) + 0.5
        z = 1 - 2 * index / n
        radius = np.sqrt(np.maximum(0.0, 1 - z * z))
        turn = np.pi * (3 - np.sqrt(5)) * index
        return np.stack([radius * np.cos(turn), radius * np.sin(turn), z], axis=1)
    if convention == "graspnet":
        index = np.arange(n, dtype=np.float32)
        z = (2 * index + 1) / n - 1
        x = np.sqrt(1 - z**2) * np.cos(2 * index * np.pi * GOLDEN_GRASPNET)
        y = np.sqrt(1 - z**2) * np.sin(2 * index * np.pi * GOLDEN_GRASPNET)
        return np.stack([x, y, z], axis=1)
    raise ValueError(f"unknown convention {convention!r}")


def within_angle(directions, target, max_angle_deg: float) -> np.ndarray:
    """(N, 3) directions -> (N,) bool: within `max_angle_deg` of `target`. For rotations pass `R[:, :, column]`."""
    cos = unit(directions) @ unit(np.asarray(target, float))
    return cos >= np.cos(np.deg2rad(max_angle_deg)) - 1e-12


def tilt_and_roll(rotations, approach, *, approach_column: int = 2, side: str = "x_unless_parallel") -> tuple[np.ndarray, np.ndarray]:
    """Read (tilt, roll) back from ANY rotations: tilt = angle of the approach column from `approach`; roll = the
    turn about that column relative to `frames_from_axis` of the same column. So an orientation set from any
    generator (Fibonacci, graspnet anchors, measured grasps) can be given robot_reach's levels."""
    rotations = np.asarray(rotations, float)
    axes = rotations[:, :, approach_column]
    tilt = np.arccos(np.clip(unit(axes) @ unit(np.asarray(approach, float)), -1.0, 1.0))
    reference = frames_from_axis(axes, approach_column=approach_column, side=side)
    relative = np.swapaxes(reference, 1, 2) @ rotations
    first, second = [(1, 2), (2, 0), (0, 1)][approach_column]
    roll = np.mod(np.arctan2(relative[:, second, first], relative[:, first, first]), 2 * np.pi)
    return tilt, roll


def view_rotations(n_views: int, n_angles: int, convention: str = "graspnet") -> np.ndarray:
    """(n_views * n_angles, 3, 3): graspnet's grasp anchors, `viewpoint_params_to_matrix(-view, angle)` for every
    view of `generate_views(n_views)` and every angle k * pi / n_angles (a parallel gripper is symmetric under a
    half turn). The approach is column 0 and points at the object (-view)."""
    views = fibonacci_directions(n_views, convention)
    return frames_from_axis(-views, rolls(n_angles) / 2, approach_column=0, side="world_z_cross")
