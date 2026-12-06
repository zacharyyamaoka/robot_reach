"""Pure point and orientation generators: numpy in, numpy out.

    from robot_reach.generators import frames, orientations, points

    belt = points.posed(points.box_lattice(size=(0.4, 0.8, 0.0), step=0.025), belt_pose)       # (P, 3)
    views = orientations.fibonacci_directions(300)                                              # (V, 3)
    cone = orientations.tilt_rings(approach=(0, 0, -1), tilt_step_deg=45, max_tilt_deg=90)      # (D, 3), tilt (D,)
    rotations = frames.frames_from_axis(cone.directions, orientations.rolls(6))                  # (D * 6, 3, 3)

The purity contract (tests/test_generators.py checks it with an ast walk, and checks that the walk goes red on a
planted violation):

1. Imports: numpy, math, dataclasses, typing, __future__, and this folder's own modules only. Never robot_reach
   (not even `from ..arm`), robot_msgs, viser, matplotlib, scipy, json, pathlib, time, os, random.
2. numpy in -> numpy out. Arrays are (N, 3) points, (N, 3) unit directions, (N, 3, 3) rotations with the approach
   in a stated column, (4, 4) poses. Angles in radians unless the name ends in `_deg`.
3. No I/O, no clock, no global state, no unseeded randomness (randomness takes an explicit `rng`).
4. Never mutates an argument; always returns a new array.

WHY a folder that imports nothing outside itself (docs/proposals/api-layout-2026-12-06.md, P2 step 1): the
generators were scattered over orientations, sampling, viewer, placement and ready, with eleven copies of the same
helpers. One home with this rule lets bam grasping (graspnet-style anchors) and robot_reach share one copy, and lets
step 2 move the folder to its own `robot_generators` package with a `git mv`.

WHY arrays, not types: the types (`OrientationSet`, `PointSet`) belong to the package that gives them meaning
(robot_reach's levels need named orientation subsets; a grasp table needs a view index). robot_msgs owns the
message types (Pose, Point); this folder owns neither, so it cannot drift from either.
"""

from . import frames, orientations, points

__all__ = ["frames", "orientations", "points"]
