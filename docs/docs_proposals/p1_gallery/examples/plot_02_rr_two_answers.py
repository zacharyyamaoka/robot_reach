"""
02 · RR arm: every point has two answers
========================================

A planar two-joint arm (shoulder + elbow). Rung 01 had one IK answer per point; here every reachable point has
**two** (elbow up and elbow down), and robot_reach keeps both, each with its own status code. A floor 15 cm under
the shoulder and the motors' torque limits knock some of them out, and the map says which and why.
"""

# %%
# The arm, its analysis, saved
# ----------------------------
# ``rr.analyze`` samples the joints (FK cloud), solves IK on a grid bounded by that cloud, and maps the joint space.
import numpy as np

import robot_reach as rr
from robot_reach.robots import rr as rr_arm

arm = rr_arm()  # L1 0.30 m, L2 0.25 m, vertical plane
result = rr.analyze(arm, floor_z=-0.15)
print(result.summary()["reach"]["branch_codes"])

# %%
# One point, both answers
# -----------------------
# ``arm.inverse`` returns every branch, ``(N, S, dof)``, with a ``Code`` per branch; ``arm.check`` re-judges them
# (limits, torque, floor), so a solver cannot overclaim.
T = np.eye(4)
T[:3, 3] = (0.30, 0.0, 0.20)
q, code = arm.inverse(T[None])
checked = arm.check(q[0], floor_z=-0.15)
for branch, (qq, c) in enumerate(zip(q[0], checked)):
    print(f"branch {branch}: q = {np.rad2deg(qq).round(1)} deg -> {rr.Code(int(c)).name}")

# %%
# The joint-space picture
# -----------------------
# Shoulder x elbow, every cell one posture, coloured by its code: the white band is where it works.
from robot_reach.plots import figures

fig = figures(result)["shoulder (J1) × elbow (J2): slice"]

# %%
# The viewer
# ----------
# ``result.display()`` opens the live viser viewer. Below is the same viewer's 3-D scene, recorded at build time with
# that point selected: drag to orbit, scroll to zoom, the timeline replays its answers.
from scene_capture import scene  # noqa: E402  (proposal helper; would ship as result.embed())

scene(result, "scenes", "02_rr", rel="../scenes/", select=(0.30, 0.0, 0.20), walk=2, color_by="IK solutions")
