"""robot_geometry_utils: pure numpy point and orientation generators, and the two typed sets they fill.

    from robot_geometry_utils import OrientationSet, PositionSet, frames, orientations, points

    belt = points.posed(points.box_lattice(size=(0.4, 0.8, 0.0), step=0.025), belt_pose)       # (P, 3)
    views = orientations.fibonacci_directions(300)                                              # (V, 3)
    cone = orientations.tilt_rings(approach=(0, 0, -1), tilt_step_deg=45, max_tilt_deg=90)      # (D, 3), tilt (D,)
    rotations = frames.frames_from_axis(cone.directions, orientations.rolls(6))                  # (D * 6, 3, 3)
    shared = OrientationSet.from_rotations(rotations, down=(0, 0, -1))                          # top_down / hemisphere masks
    targets = PositionSet("belt", belt)                                                         # named (P, 3)

The purity contract (tests/test_purity.py checks it with an ast walk, and checks that the walk goes red on a planted
violation):

1. Imports: numpy, math, re, collections.abc, dataclasses, typing, __future__, and this package's own modules only.
   Never robot_reach, robot_msgs, viser, matplotlib, scipy, json, pathlib, time, os, random.
2. numpy in -> numpy out. Arrays are (N, 3) points, (N, 3) unit directions, (N, 3, 3) rotations with the approach
   in a stated column, (4, 4) poses. Angles in radians unless the name ends in `_deg`.
3. No I/O, no clock, no global state, no unseeded randomness (randomness takes an explicit `rng`).
4. Never mutates an argument; always returns a new array.

WHY its own package, numpy only (Zach, 2026-12-06: "Pure numpy things with typed boundaries… the right package name is
like robot_geometry_utils… sampling points inside boxes, doing orientations… The type name tells you what it is; the
backend is free to change"): it was `robot_reach.generators` + robot_reach's `PositionSet` / `OrientationSet`
(docs/proposals/api-layout-2026-12-06.md in robot_reach, P2 + P5). One home lets robot_reach, robot_placement,
robot_ready_pose and bam grasping (graspnet-style anchors) share one copy instead of eleven.

WHY arrays from the generators, types only at the boundary: robot_msgs owns the message types (Pose, Point); the
generators return plain arrays so any consumer can wrap them, and `PositionSet` / `OrientationSet` are the two names a
reach analysis takes.
"""

from . import frames, orientations, points
from .sets import DOWN, SUBSETS, OrientationSet, PositionSet, default_subsets

__all__ = ["DOWN", "SUBSETS", "OrientationSet", "PositionSet", "default_subsets", "frames", "orientations", "points"]
__version__ = "0.1.0"
