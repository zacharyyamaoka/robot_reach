"""
13 · Comparing arms: UR3e, UR5e, UR10e in one scene
===================================================

Which arm for this cell? `reach.compare` puts finished analyses side by side; nothing is recomputed. Every robot
stands at its base (the origin, until you move it), ONE level is selected for all of them together, each robot's
level is a see-through shell traced around its voxels (never a convex hull, which over-claims), and a work box gets
a robots × levels table: the share of the box each robot covers from where its base is now.
"""

# %%
# Three analyses on one grid
# --------------------------
# The three UR e-Series arms differ only in their DH lengths, so one closed-form IK serves all three. One voxel step
# for all (15 cm: coarse, so this page builds quickly; volumes are good to about a voxel layer). Each grid is fitted to
# its own FK cloud, so the lattices can be out of phase: a world point is then read from each robot's nearest voxel,
# and `edge_error()` states the worst snap per robot (0 = exact).
import dataclasses

import robot_reach as reach
from robot_reach.robots import ur5e

UR_DH = {  # Universal Robots' published DH parameters (m)
    "ur3e": {"d1": 0.15185, "a2": -0.24355, "a3": -0.2132, "d4": 0.13105, "d5": 0.08535, "d6": 0.0921},
    "ur5e": {"d1": 0.1625, "a2": -0.425, "a3": -0.3922, "d4": 0.1333, "d5": 0.0997, "d6": 0.0996},
    "ur10e": {"d1": 0.1807, "a2": -0.6127, "a3": -0.57155, "d4": 0.17415, "d5": 0.11985, "d6": 0.11655},
}
config = reach.ReachConfig(step=0.15, joint_cells=31, orientation=reach.OrientationConfig(roll_step_deg=120))
results = {name: reach.analyze(dataclasses.replace(ur5e(dh=dh), name=name), config) for name, dh in UR_DH.items()}

cmp = reach.compare(results, colors={"ur3e": "#E69F00", "ur5e": "#0072B2", "ur10e": "#009E73"})
for level in ("reachable", "hemisphere"):
    cmp.set_level(level)
    print(f"{level:10s} volume (m³):", {name: round(v, 3) for name, v in cmp.volumes().items()})
print("worst snap to each robot's lattice (mm):", {name: round(e * 1000) for name, e in cmp.edge_error().items()})

# %%
# Coverage of a work box
# ----------------------
# A 0.6 × 0.4 × 0.2 m box in front of the bases: the share of it each robot reaches, per level.
box = reach.Box(center=(0.45, 0.0, 0.10), size=(0.6, 0.4, 0.2))
coverage = cmp.box_coverage(box).as_dict()
print(f"{'':8s}" + "".join(f"{lv:>12s}" for lv in ("reachable", "top_down", "hemisphere", "dexterous")))
for name, row in coverage.items():
    print(f"{name:8s}" + "".join(f"{row[lv]:12.0%}" for lv in ("reachable", "top_down", "hemisphere", "dexterous")))

# %%
# Move a base
# -----------
# `set_pose(name, (x, y, z, roll, pitch, yaw))`: the UR10e 1.2 m along x, facing back. Coverage follows; nothing reruns.
cmp.set_pose("ur10e", (1.2, 0.0, 0.0, 0.0, 0.0, 3.14159))
print("UR10e moved, its coverage of the box:", {lv: f"{f:.0%}" for lv, f in cmp.box_coverage(box).as_dict()["ur10e"].items()})
cmp.set_pose("ur10e", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

# %%
# The outline atlas
# -----------------
# A static picture for a report: levels as columns; top view, side section and volume as rows; one outline per robot.
from robot_reach.plots import outline_atlas

cmp.set_level("reachable")
fig = outline_atlas(cmp)

# %%
# The compare viewer
# ------------------
# `cmp.display()` opens it. Recorded here: the three reachable shells cut open by the section plane, then the
# Workspace selector switched to hemisphere for every robot at once.
from robot_reach.embed import embed


def to_hemisphere(viewer, rec):
    viewer.set_level("hemisphere")
    rec.pause(3.0)
    viewer.set_level("reachable")


embed(cmp, "13_compare", story=to_hemisphere, distance=0.9)
