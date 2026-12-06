# robot_geometry_utils

Pure numpy point and orientation generators, and the two typed sets they fill: `PositionSet` (named positions) and
`OrientationSet` (one shared set of tool orientations, with its `down` direction and the top-down / hemisphere masks
it defines). numpy is the only runtime dependency.

```python
import numpy as np
from robot_geometry_utils import OrientationSet, PositionSet, frames, orientations, points

belt_pose = frames.pose(frames.rotations_about_axis(2, np.deg2rad(30.0)), (0.45, 0.10, 0.05))
belt = PositionSet("belt", points.posed(points.box_lattice((0.40, 0.60, 0.0), 0.025), belt_pose))   # (P, 3), named
shared = OrientationSet.sample(down=(0, 0, -1), tilt_step_deg=45, n_rolls=6)    # 22 directions x 6 rolls = 132
views = OrientationSet.from_rotations(orientations.view_rotations(300, 12, "robot_reach"))  # any generator's rotations
print(len(belt), shared.describe(), views.tested("top_down"))
```

Install (its own distribution, kept inside the public robot_reach repo until it gets a repo of its own):

```bash
pip install "robot-geometry-utils @ git+https://github.com/zacharyyamaoka/robot_reach@main#subdirectory=packages/robot_geometry_utils"
```

Run the tests (the one-line launcher):

```bash
uv run --isolated --directory /home/bam/robot_reach/packages/robot_geometry_utils --extra test python -m pytest -q
```

WHY a subdirectory of robot_reach (2026-12-06): robot_reach is public and depends on this at runtime, so it must be
installable from outside; a separate repo was private. Its own repo later, history kept:
`git -C /home/bam/robot_reach subtree split --prefix=packages/robot_geometry_utils -b robot_geometry_utils-split`.

## What is here

| Module | What it makes (arrays in, arrays out) |
|---|---|
| `frames` | `unit`, `frames_from_axis` (one axis + rolls -> rotations; tool +Z or graspnet's +X), `rotations_about_axis`, `rodrigues`, `plane_basis` (never NaN), `pose`, `poses`, `angle_to` |
| `orientations` | `tilt_rings`, `rolls`, `rolls_every`, `fibonacci_directions` (robot_reach's or graspnet's convention), `within_angle`, `tilt_and_roll` (read back from any rotations), `view_rotations` (graspnet's anchors) |
| `points` | `box_lattice`, `posed`, `in_box`, `surface_grid`, `in_sphere`, `sphere_lattice`, `shell_lattice`, `sphere_surface`, `voxel_keys`, `fit_shapes` / `fit_lattice` (the tightest of box / sphere / cylinder / hull around a cloud) |
| `sets` | `PositionSet(name, positions, source)`, `OrientationSet` (`sample`, `from_rotations`, `down`, `masks`, `tested`, `describe`) |

## The purity contract

Checked by `tests/test_purity.py` (an ast walk that is itself shown going red on a planted mutant, plus a
fresh-interpreter import that must pull in no robot_* package):

1. Imports: numpy and the stdlib's math / re / collections / dataclasses / typing, and this package only.
2. numpy in -> numpy out; angles in radians unless the name ends in `_deg`.
3. No I/O, no clock, no global state, no unseeded randomness.
4. Never mutates an argument.

## Where it came from

`robot_reach.generators` + robot_reach's `PositionSet` / `OrientationSet`, moved out on 2026-12-06 (Zach: "Pure numpy
things with typed boundaries… the right package name is like robot_geometry_utils… The type name tells you what it is;
the backend is free to change"). robot_reach imports them and re-exports both types, so `reach.PositionSet` and
`reach.OrientationSet` are these classes. The golden-number tests check the moved code against numbers frozen from
robot_reach before the move.

Used by: [robot_reach](https://github.com/zacharyyamaoka/robot_reach),
[robot_placement](https://github.com/zacharyyamaoka/robot_placement),
[robot_ready_pose](https://github.com/zacharyyamaoka/robot_ready_pose).
