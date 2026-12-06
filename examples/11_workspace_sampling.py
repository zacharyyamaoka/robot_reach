"""
11 · Workspace sampling: checked poses for a task
=================================================

Downstream code (a dataset generator, a motion test, a calibration routine) wants **poses the arm can actually
reach**, with the IK solution that reaches them. `result.workspace()` gives regions to draw them from: one region type,
the four levels as built-in entries, and filters that return regions (`inside(box)`, `only(elbow="up")`,
`within(deg)`). Every pose handed out is an IK answer the analysis solved and re-checked: a filter never overclaims.
"""

# %%
# Regions
# -------
import numpy as np

import robot_reach as reach
from robot_reach.robots import ur5e

result = reach.analyze(ur5e(), reach.ReachConfig(steps_across=12, joint_cells=31,
                                                 orientation=reach.OrientationConfig(roll_step_deg=90)))
ws = result.workspace()
belt = reach.Box(center=(0.50, 0.0, 0.10), size=(0.40, 0.60, 0.20))
region = ws.hemisphere.inside(belt).only(elbow="up")
print("built-in regions:", list(ws.regions))
for label, r in (("hemisphere", ws.hemisphere), ("  .inside(belt)", ws.hemisphere.inside(belt)),
                 ("  .only(elbow='up')", region)):
    print(f"{label:20s} {len(r.positions):4d} grid points, {r.n_solutions:7,d} checked IK solutions")
print("its solutions by IK configuration:", region.count_by_configuration())

# %%
# Sample poses, pairs, your own region
# ------------------------------------
rng = np.random.default_rng(0)
samples = region.sample(5, rng)
for i in range(len(samples)):
    xyz = samples.pose[i, :3, 3]
    print(f"pose {i}: xyz {xyz.round(3)} m · {samples.configuration_name(i)}")
pairs = region.sample_pairs(100, rng)  # (100, 2): A -> B, both in ONE IK configuration
print("pairs:", pairs.shape, "· same configuration at both ends:", bool((pairs.configuration[:, 0] == pairs.configuration[:, 1]).all()))
ws.regions.register("steep", ws.hemisphere.within(30))  # approach within 30° of straight down: now ws.regions["steep"]
print("registered:", "steep" in ws.regions, "·", len(ws.regions["steep"].positions), "grid points")

# %%
# Every sample is a checked IK answer
# -----------------------------------
# Re-run FK on the stored solutions: each lands on its pose.
arm = result.arm
T, _ok = arm.forward(samples.q)
err = np.linalg.norm(T[:, :3, 3] - samples.pose[:, :3, 3], axis=1)
print(f"FK of the sampled q vs the sampled pose: worst {err.max() * 1000:.3f} mm")
assert err.max() < 1e-6 and (arm.check(samples.q) == reach.Code.OK).all()

# %%
# Into robot_msgs
# ---------------
# The rest of the stack speaks robot_msgs: `Pose` and `JointState`, one per sample.
pose = samples.poses()[0]
joints = samples.joint_states()[0]
print(type(pose).__name__, pose)
print(type(joints).__name__, joints.name, np.rad2deg(joints.position).round(1))

# %%
# The viewer
# ----------
# The hemisphere level, the belt box drawn into the same scene, and the five sampled tool poses as frames.
from robot_reach.embed import embed


def show_samples(viewer):
    from viser.transforms import SO3

    scene = viewer.server.scene
    scene.add_box("/docs/belt", dimensions=belt.size, position=belt.center, color=(15, 76, 129), opacity=0.15)
    for i, T in enumerate(samples.pose):
        scene.add_frame(f"/docs/sample_{i}", wxyz=SO3.from_matrix(T[:3, :3]).wxyz, position=tuple(T[:3, 3]),
                        axes_length=0.08, axes_radius=0.004)


embed(result, "11_sampling", setup=show_samples)
