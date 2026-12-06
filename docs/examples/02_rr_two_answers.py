"""
02 · RR arm: every point has two answers
========================================

A planar two-joint arm (shoulder + elbow) in the vertical plane. Page 01 had one answer per point; here every
reachable point has **two** IK solutions (elbow up and elbow down), and robot_reach keeps both, each with its own
status code. A floor 15 cm under the shoulder and the motors' torque limits knock some of them out, and the map says
which and why.
"""

# %%
# The arm and its analysis
# ------------------------
# `ReachConfig` says how to compute; here only a floor plane (a convenience for toy arms). `analyze` samples the joints
# (the FK cloud), solves IK on a grid of positions bounded by that cloud, and maps joint space.
import numpy as np

import robot_reach as reach
from robot_reach.robots import rr

arm = rr()  # L1 0.30 m, L2 0.25 m, motor limits 3.0 / 1.5 N·m
result = reach.analyze(arm, reach.ReachConfig(floor_z=-0.15))
summary = result.summary()["reach"]
print(f"{summary['positions']} grid positions, {summary['ik_branches']} IK branches each")
print("every branch's code:", summary["branch_codes"])

# %%
# One point, both answers
# -----------------------
# `arm.inverse` returns every branch, `(N, S, dof)`, with a `Code` per branch; `arm.check` re-judges them (limits,
# FK, floor, torque, singularity), so a solver cannot overclaim.
T = np.eye(4)
T[:3, 3] = (0.30, 0.0, 0.20)
q, code = arm.inverse(T[None])
for branch, (q_branch, verdict) in enumerate(zip(q[0], arm.check(q[0], floor_z=-0.15))):
    print(f"branch {branch}: q = {np.rad2deg(q_branch).round(1)} deg  ->  {reach.Code(verdict).name}")

# %%
# The joint-space picture
# -----------------------
# Shoulder × elbow, every cell one posture, coloured by its code: green works; the rest is why not (outside the
# limits, over torque, into the floor).
from robot_reach.plots import figure

fig = figure(result, "shoulder (J1) × elbow (J2): slice")

# %%
# The viewer
# ----------
# The same viewer `result.display()` opens, recorded while this page built: the map coloured by how many IK solutions
# work at each point, then (on the scene's own timeline) the point (0.30, 0, 0.20) clicked and both answers stepped.
from robot_reach.embed import embed

embed(result, "02_rr", select=(0.30, 0.0, 0.20), walk=2, color_by="IK solutions")
