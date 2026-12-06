"""
10 · Why it fails: IKFailure codes, the failure view, holes
===========================================================

A map that only says "works" is half an answer. Every IK answer robot_reach stores carries a `Code`, and every
failure code is one robot_msgs `IKFailure` member, 1:1: the vocabulary the rest of the robot stack already speaks.
This page reads them back: why each unreachable point fails, and which failing points are **holes** (enclosed by the
workspace, so you would expect them to work). The 3-joint shoulder from page 04 has the most reasons to fail: limits,
torque, a floor and singularities.
"""

# %%
# The vocabulary
# --------------
from collections import Counter

import numpy as np

import robot_reach as reach
from robot_reach.codes import FAILURES
from robot_reach.failures import failing_points, reason_text
from robot_reach.robots import shoulder3

for code, failure in FAILURES.items():
    print(f"Code.{code.name:22s} -> IKFailure.{failure.name}")
assert reach.Code.NO_SOLUTION.failure.name == "UNREACHABLE"

# %%
# Why each point fails
# --------------------
# A point that no answer reaches is coloured by the reason **closest to working** found there (fix it and the point
# comes back): singular, then torque, collision, limits, ... and plain "unreachable" last.
result = reach.analyze(shoulder3(), reach.ReachConfig(floor_z=0.0))
m = result.reach
idx, reason = failing_points(m, "unreachable", rule="closest")
print(f"{len(idx)} of {m.n_positions} grid points have no working answer:")
for code, n in Counter(reason.tolist()).most_common():
    print(f"  {n:5d}  {reason_text(code)}")

# %%
# Holes: failures the workspace encloses
# --------------------------------------
# Most failing points are outside the reach. A hole is a failing point with no path to the outside of the grid
# without crossing working points: per horizontal layer (a belt, a table) or as a 3-D void.
from robot_reach.holes import find_holes

holes = find_holes(m.positions, result.point_set("bubble").step, inside=m.levels() >= 3)
in_layer = np.nonzero(holes.slice_hole)[0]
print(f"{holes.n_slice_holes} holes across the horizontal layers ({len(in_layer)} points), {holes.n_voids} 3-D voids")
reasons_in_holes = Counter(np.asarray(reason)[np.isin(idx, in_layer)].tolist())
print("why the hole points fail:", {reason_text(c).split(":")[0]: n for c, n in reasons_in_holes.items()})

# %%
# The failures, one slice
# -----------------------
import matplotlib.pyplot as plt

from robot_reach.failures import failure_rgb

y0 = m.positions[np.argmin(np.abs(m.positions[:, 1])), 1]  # the grid layer nearest y = 0
row = np.isclose(m.positions[idx, 1], y0)
fig, ax = plt.subplots(figsize=(6, 4))
for code in np.unique(reason[row]):
    pick = row & (reason == code)
    ax.scatter(m.positions[idx[pick], 0], m.positions[idx[pick], 2], s=28, marker="s",
               color=failure_rgb(np.array([code]))[0] / 255, label=reason_text(code).split(":")[0])
ok = np.isclose(m.positions[:, 1], y0) & (m.levels() >= 3)
ax.scatter(m.positions[ok, 0], m.positions[ok, 2], s=28, marker="s", color="#2ea043", label="works")
ax.axhline(0.0, color="k", linewidth=0.8)
ax.set_aspect("equal"), ax.set_xlabel("x (m)"), ax.set_ylabel("z (m)"), ax.set_title("slice y = 0: why it fails (floor at z = 0)")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()

# %%
# The viewer's failure view
# -------------------------
# Colour by "failure reason": only the points that do not work, coloured by why. Then a failing point is clicked and
# its IK answers stepped: each rejected answer is drawn as a red ghost with its stored reason.
from robot_reach.embed import embed

failing_xyz = m.positions[idx[np.argmax(reason == reach.Code.TORQUE_LIMIT)]]
print("clicked:", failing_xyz.round(3), "->", reason_text(reason[np.argmax(reason == reach.Code.TORQUE_LIMIT)]))
embed(result, "10_failures", color_by="failure reason", select=failing_xyz, walk=3)
