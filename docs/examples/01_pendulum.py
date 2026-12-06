"""
01 · Pendulum: one joint, a circle
==================================

The most trivial arm there is: one motor, one 0.30 m link, 0.5 kg at the tip. Where can the tip go? On a circle, so
there is no volume to grid. The question worth asking is the joint's: which angles can the motor *hold* against
gravity? Every answer comes with a status code saying why not.
"""

# %%
# The arm, analysed
# -----------------
# An `Arm` is its forward and inverse kinematics as batched numpy functions (page 14 writes one). `analyze` samples
# the joint (the FK cloud), classifies every sample and maps joint space. A curve has no grid of positions, so there is
# no reach map (`result.reach is None`).
import numpy as np

import robot_reach as reach
from robot_reach.robots import pendulum

arm = pendulum()  # L = 0.30 m, 0.5 kg at the tip, motor limit 1.0 N·m
print(arm.description)
result = reach.analyze(arm)
print("FK samples by code:", result.summary()["fk_sample_codes"])
print("reach map:", result.reach)

# %%
# Which angles hold
# -----------------
# `arm.check(q)` re-judges any joint configuration: limits, FK, collision, torque, singularity, first failure wins.
# Gravity torque at the motor is m·g·L·cos(q), so the motor holds only where the link hangs steeply enough.
q = np.deg2rad(np.arange(-180, 181, 30))[:, None]
for angle, code in zip(np.rad2deg(q[:, 0]), arm.check(q)):
    print(f"q = {angle:+5.0f}°  torque {arm.gravity_torque(np.deg2rad([[angle]]))[0, 0]:+.2f} N·m  ->  {reach.Code(code).name}")

limit = np.rad2deg(np.arccos(1.0 / (0.5 * 9.81 * 0.30)))
print(f"holds where |q| >= {limit:.1f}° from horizontal")

# %%
# The joint line
# --------------
# The 1-DOF picture: the gravity torque along the joint's whole range against the motor limit.
from robot_reach.plots import figure

fig = figure(result, "q1 (J1): torque line")

# %%
# The viewer
# ----------
# `result.display()` opens the live viewer. Below is the same viewer's 3-D scene, recorded while this page was built:
# the FK cloud (the circle the tip can reach, coloured by code) and the arm. Drag to orbit, scroll to zoom.
from robot_reach.embed import embed

embed(result, "01_pendulum")
