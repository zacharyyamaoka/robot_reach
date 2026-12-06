"""
04 · 3-joint shoulder: into 3-D, with a floor
=============================================

Add a yaw joint under the RR and the arm leaves the plane: yaw + shoulder pitch + elbow, the positioning part of
an arm. Every point now has up to **four** IK answers: reach forward or over the back (yaw, yaw + 180°), times
elbow up / down. The floor is the plane z = 0 under the shoulder; any posture that puts a link through it is an
environment collision.
"""

# %%
# The arm and its analysis
# ------------------------
import numpy as np

import robot_reach as reach
from robot_reach.robots import shoulder3

arm = shoulder3()
print(arm.description)
result = reach.analyze(arm, reach.ReachConfig(floor_z=0.0))
summary = result.summary()["reach"]
print(f"{summary['positions']} grid positions (the FK cloud's hull, not its box), {summary['ik_branches']} IK branches")
print("IK branches by code:", summary["branch_codes"])

# %%
# Four answers at one point
# -------------------------
T = np.eye(4)
T[:3, 3] = (0.25, 0.10, 0.30)
q, code = arm.inverse(T[None])
for branch, (q_branch, verdict) in enumerate(zip(q[0], arm.check(q[0], floor_z=0.0))):
    print(f"branch {branch}: q = {np.rad2deg(q_branch).round(0)} deg  ->  {reach.Code(verdict).name}")

# %%
# Sweep, not slice
# ----------------
# With three joints, a picture of two of them must say what the third does. A **slice** holds it at home; a **sweep**
# tries postures of the others in every cell and shades the cell by how many work.
from robot_reach.plots import figure

fig = figure(result, "shoulder (J2) × elbow (J3): sweep")

# %%
# The viewer
# ----------
# A cut at y = 0 shows the inside of the shell; then a point is clicked and its four branches are stepped.
from robot_reach.embed import embed


def cut_open(viewer):
    viewer.g_cut.value = "y"
    viewer.g_cut_at.value = 0.0


embed(result, "04_shoulder3", setup=cut_open, select=(0.25, 0.10, 0.30), walk=4, color_by="IK solutions")
