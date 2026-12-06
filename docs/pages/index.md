# robot_reach

**Reachability of any robot arm, from FK and IK passed in as pure functions.** Compute once where the arm can go and
which postures work there, with a reason for every "why not"; save it; look at it in the viewer any time later.

```python
import robot_reach as reach
from robot_reach.robots import ur5e

result = reach.analyze(ur5e())        # compute once
result.save("out/ur5e")               # plain files, no pickle
reach.load("out/ur5e").display()      # the viser viewer
```

## How these docs work

Every page under **Examples** is one runnable script, executed while this site builds: the code, what it printed, its
figures, then **the viewer's 3-D scene**, recorded from the real viewer and played back in the page (drag to orbit,
scroll to zoom, the timeline replays the click). If an example stops working, the docs stop building, so what you read
here ran against the code on `main`.

The ladder climbs from the most trivial arm to the full library:

| | Page | What it adds |
|---|---|---|
| 01 | [Pendulum](examples/01_pendulum.md) | one joint: a circle, and the angles the motor can hold |
| 02 | [RR arm](examples/02_rr_two_answers.md) | every point has two IK answers; each gets its own status code |
| 03 | [Five-bar](examples/03_five_bar.md) | a closed chain whose FK can fail ("cannot close") |
| 04 | [3-joint shoulder](examples/04_shoulder3.md) | into 3-D, with a floor |
| 05 | [UR5e](examples/05_ur5e.md) | six joints, eight closed-form IK solutions, orientations, IK configurations |
| 06 | [A URDF with a gripper](examples/06_urdf_with_gripper.md) | any URDF, its meshes, the reach of the fingers |
| 07 | [ReachConfig](examples/07_reach_config.md) | voxel step, orientation steps, the down direction |
| 08 | [Named position sets](examples/08_named_position_sets.md) | the bubble plus a dense box and a point |
| 09 | [Reading the levels](examples/09_reading_the_levels.md) | reachable ⊃ top-down ⊃ hemisphere ⊃ dexterous |
| 10 | [Why it fails](examples/10_why_it_fails.md) | IKFailure codes, the failure view, holes |
| 11 | [Workspace sampling](examples/11_workspace_sampling.md) | regions, `inside(box)`, checked poses as robot_msgs |
| 12 | [Saving and loading](examples/12_save_and_load.md) | the files, their schema, old files still load |
| 13 | [Comparing arms](examples/13_comparing_arms.md) | UR3e / UR5e / UR10e in one scene |
| 14 | [Bring your own arm](examples/14_bring_your_own_arm.md) | an `Arm` from your own `fk` / `ik` |

Then: [what robot_reach does and doesn't](scope.md), [how it fits together](diagram.md) (types and the functions
between them) and the [API reference](api.md).

## Install

robot_reach and two of its dependencies are not on PyPI yet; install all three from GitHub (the viewer is the `viz`
extra):

```bash
pip install "robot-msgs @ git+https://github.com/zacharyyamaoka/robot_msgs@main" "robot-geometry-utils @ git+https://github.com/zacharyyamaoka/robot_reach@main#subdirectory=packages/robot_geometry_utils" "robot-reach[viz] @ git+https://github.com/zacharyyamaoka/robot_reach@main"
python -m robot_reach examples
```

Source: [github.com/zacharyyamaoka/robot_reach](https://github.com/zacharyyamaoka/robot_reach) ·
landing page with the viewer's hero video: [zacharyyamaoka.github.io/robot_reach](https://zacharyyamaoka.github.io/robot_reach/).
