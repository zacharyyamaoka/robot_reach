# What robot_reach does (and doesn't)

**robot_reach answers one question: what can this arm reach, and why not where it can't.** You hand it an arm as
forward and inverse kinematics (two batched functions, or a URDF); it asks every orientation of ONE orientation set at
every position of one or more position sets, keeps every IK solution, re-checks each one itself, and gives every
failure a reason. The answer is plain arrays on disk and a viewer.

## It does

| | What | Where to see it |
|---|---|---|
| **In** | Any arm: your `fk(q)` / `ik(T)` (batched numpy), the built-in arms, or a URDF / `RobotDescription` (numeric IK when there is no closed form) | [01](examples/01_pendulum.md)–[06](examples/06_urdf_with_gripper.md), [14](examples/14_bring_your_own_arm.md) |
| **Asked** | Positions × ONE orientation set: the FK-bounded grid (the "bubble") and any named `PositionSet` (a dense box, a few points); the set's down direction defines top-down and hemisphere | [07](examples/07_reach_config.md), [08](examples/08_named_position_sets.md) |
| **Verified** | Every IK claim re-checked: joint limits (±2π twins), FK round trip, collision codes your FK / IK return, gravity torque, singularity. A lazy solver cannot overclaim. | [02](examples/02_rr_two_answers.md), [10](examples/10_why_it_fails.md) |
| **Explained** | Every failing answer carries a robot_msgs `IKFailure` reason; the failure view colours points by it; holes (enclosed gaps) are found | [10](examples/10_why_it_fails.md) |
| **Levels** | reachable ⊃ top-down ⊃ hemisphere ⊃ dexterous, four masks over one map; a level the orientation set never tested is reported "not tested", never claimed | [09](examples/09_reading_the_levels.md) |
| **Out** | Checked poses to sample (regions, `inside(box)`, one IK configuration), as robot_msgs `Pose` / `JointState`; files without pickle, readable forever; a side-by-side comparison of finished analyses | [11](examples/11_workspace_sampling.md)–[13](examples/13_comparing_arms.md) |
| **Seen** | One viser viewer (`result.display()`), a compare viewer, and the same scenes recorded into these pages | every page |

## It doesn't

- **Model collisions.** Collision is your FK / IK's job: return `Code.SELF_COLLISION` / `ENVIRONMENT_COLLISION`
  and every view shows it. `ReachConfig(floor_z=)` is a convenience floor for toy arms, nothing more.
- **Plan motion.** It says which poses are reachable and with which IK solutions, not how to move between them.
- **Ask a pose its own orientation.** Every position gets the analysis' one orientation set; a different set is a
  different analysis.
- **Place the robot or choose its ready pose.** Those are add-ons in their own packages, built on this one:
  [robot_placement](https://github.com/zacharyyamaoka/robot_placement) (where to bolt the base so it covers a box)
  and [robot_ready_pose](https://github.com/zacharyyamaoka/robot_ready_pose) (ready and rest poses). robot_reach never
  imports them.
- **Several chains at once.** One serial chain (or one closed mechanism with one tool) per `Arm` today.

The point / orientation generators and the two input types (`PositionSet`, `OrientationSet`) live in
[robot_geometry_utils](https://github.com/zacharyyamaoka/robot_reach/tree/main/packages/robot_geometry_utils)
(numpy only); robot_reach re-exports both types.
