"""
05 · UR5e: six joints, eight answers, orientations
==================================================

A real arm: the UR5e with its closed-form IK, which returns all **eight** solutions for a pose (shoulder front / back
× elbow up / down × wrist flip). Now position is not enough: the tool must also point somewhere. robot_reach asks
every orientation of ONE orientation set (by default 22 approach directions × 6 rolls = 132) at every grid position,
and names each working solution's **IK configuration** from its own posture.
"""

# %%
# The analysis
# ------------
# The default grid is 18 steps across the reach; this page uses 12 (as the `python -m robot_reach examples` gallery
# does) so it builds in seconds. No floor: the arm is in free space, as you never know how it will be mounted.
import numpy as np

import robot_reach as reach
from robot_reach.robots import ur5e

arm = ur5e()
config = reach.ReachConfig(steps_across=12, joint_cells=61)
result = reach.analyze(arm, config)
summary = result.summary()["reach"]
print(f"{summary['positions']} positions x {summary['orientations']} orientations = {summary['targets']:,} targets")
print(f"{summary['ik_branches']} IK branches per target; {summary['ok_solutions']:,} verified solutions")
print("branches by code:", summary["branch_codes"])

# %%
# One pose, eight answers, each named
# -----------------------------------
# Straight down, 0.45 m in front of the base. `arm.configurations` names a solution from its posture (never from
# the solver's slot: the closed form's elbow sign flips meaning with the shoulder).
T = np.eye(4)
T[:3, :3] = np.diag([1.0, -1.0, -1.0])  # tool z pointing down
T[:3, 3] = (0.45, 0.10, 0.20)
q, code = arm.inverse(T[None])
verdicts = arm.check(q[0])
names = arm.configurations.configuration(q[0])
for q_branch, verdict, cfg in zip(q[0], verdicts, names):
    print(f"{arm.configurations.name(cfg):40s} {reach.Code(verdict).name:8s} q = {np.rad2deg(q_branch).round(0)}")
assert (verdicts == reach.Code.OK).sum() == 8  # this pose is well inside the reach: all eight work

# %%
# Only some configurations
# ------------------------
# A cell that must never flip its elbow: keep only elbow-up solutions. The map is filtered, not recomputed: every
# stored solution already carries its configuration (`ReachMap.sol_config`).
up = result.reach.filtered(arm.configurations.allowed(elbow="up"))
print(f"verified solutions, any configuration: {len(result.reach.sol_index):,}")
print(f"verified solutions, elbow up only:     {len(up.sol_index):,}")
print(f"targets (position x orientation) that work: {int(result.reach.valid_mask.sum()):,} -> elbow up: {int(up.valid_mask.sum()):,}")

# %%
# Joint space, swept
# ------------------
# Shoulder lift × elbow, each cell tried at 48 postures of the other four joints: the shade is the share that works.
from robot_reach.plots import figure

fig = figure(result, "shoulder_lift (J2) × elbow (J3): sweep")

# %%
# The viewer
# ----------
# Coloured by workspace level (page 09 reads them). The point (0.45, 0.10, 0.20) is clicked; its IK solutions are
# stepped at the first orientation, then the orientations where that configuration keeps working.
from robot_reach.embed import embed

embed(result, "05_ur5e", select=(0.45, 0.10, 0.20), walk=3, orient=3)
