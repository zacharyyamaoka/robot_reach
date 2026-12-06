"""robot_generators (SPIKE, proposal only): pure point and orientation generators.

    from robot_generators import points, orientations, frames

    belt = points.posed(points.box_lattice(size=(0.4, 0.8, 0.0), step=0.025), belt_pose)       # (P, 3)
    views = orientations.fibonacci_directions(300)                                              # (V, 3) graspnet's views
    cone = orientations.tilt_rings(approach=(0, 0, -1), tilt_step_deg=45, max_tilt_deg=90)      # (D, 3), tilt (D,)
    rotations = frames.frames_from_axis(cone.directions, orientations.rolls(6))                  # (D * 6, 3, 3)

The purity contract (checked by tests/test_purity.py in this folder, mutation-tested):

1. Imports: numpy, math, dataclasses, typing, __future__ only. Never robot_reach, robot_msgs, viser, matplotlib,
   scipy, json, pathlib, time, os, random.
2. numpy in -> numpy out. Arrays are (N, 3) points, (N, 3) unit directions, (N, 3, 3) rotations with the
   approach in a stated column, (4, 4) poses. Angles in radians unless the name ends in `_deg`.
3. No I/O, no clock, no global state, no unseeded randomness (randomness takes an explicit `rng`).
4. Never mutates an argument; always returns a new array.

WHY arrays, not types: the types (`OrientationSet`, `PointSet`) belong to the package that gives them meaning
(robot_reach's levels need tilt rings; bam grasping's views need a view index). robot_msgs owns the message
types (Pose, Point); this package owns neither, so it cannot drift from either.
"""

from . import frames, orientations, points

__all__ = ["frames", "orientations", "points"]
