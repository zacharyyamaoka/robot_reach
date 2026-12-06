"""
03 · Five-bar: a closed chain whose FK can fail
===============================================

Two motors side by side drive two legs that meet at the tool. Unlike the serial RR, this arm's forward kinematics
can **fail**: for some motor angles the two distal links cannot meet. robot_reach takes that as an FK that returns a
code per posture (`fk(q) -> (T, ok)`), and it shows up in joint space as a hole labelled "linkage cannot close".
IK has four branches (each leg bends one of two ways); the arm's own `singular` test flags postures where a leg folds
straight or the distal links line up.
"""

# %%
# The arm and its analysis
# ------------------------
import numpy as np

import robot_reach as reach
from robot_reach.failures import reason_text
from robot_reach.robots import five_bar

arm = five_bar()  # motors 0.12 m apart, proximal 0.20 m, distal 0.24 m (illustrative, not any real arm)
print(arm.description)
result = reach.analyze(arm)
print("FK samples by code:", result.summary()["fk_sample_codes"])
print("IK branches by code:", result.summary()["reach"]["branch_codes"])

# %%
# FK that fails
# -------------
# Spread the motors apart and the legs cannot meet: the FK says so instead of returning a made-up pose.
q = np.deg2rad([[120.0, 60.0], [170.0, 10.0], [200.0, -40.0]])
T, fk_code = arm.forward_codes(q)
for angles, c, pose in zip(np.rad2deg(q), fk_code, T):
    where = "no pose" if not np.isfinite(pose[:3, 3]).all() else f"tool at x={pose[0, 3]:+.3f} z={pose[2, 3]:+.3f} m"
    print(f"motors {angles.round(0)} deg -> {reason_text(c)}: {where}")

# %%
# Joint space: the hole where it cannot close
# -------------------------------------------
from robot_reach.plots import figure

fig = figure(result, "motor_left (J1) × motor_right (J2): slice")

# %%
# The viewer
# ----------
# Coloured by the number of IK solutions; then a point above the motors is clicked and its branches stepped (a
# rejected branch is drawn as a red ghost with its stored reason).
from robot_reach.embed import embed

embed(result, "03_five_bar", select=(0.0, 0.0, 0.30), walk=3, color_by="IK solutions")
