"""
09 · Reading the levels: reachable ⊃ top-down ⊃ hemisphere ⊃ dexterous
======================================================================

Every grid point gets the best **workspace level** it reaches, judged over the orientation set:

* **reachable**: at least one orientation works;
* **top-down**: straight along the down direction, at every roll (top-down picking);
* **hemisphere**: every approach in the hemisphere around down, every roll;
* **dexterous**: every sampled orientation.

Nested: each includes the next. All four are masks over ONE map: no extra IK is run to read them.
"""

# %%
# The map and its levels
# ----------------------
import numpy as np

import robot_reach as reach
from robot_reach.robots import ur5e

arm = ur5e()
result = reach.analyze(arm, reach.ReachConfig(steps_across=12, joint_cells=31,
                                              orientation=reach.OrientationConfig(roll_step_deg=90)))
m = result.reach
levels = m.levels()  # (P,) the best level per point: 0 nothing, 3 reachable ... 6 dexterous
for k in (3, 4, 5, 6):
    print(f"{reach.LEVEL_NAMES[k]:12s} at least: {np.sum(levels >= k):4d} points ({np.mean(levels >= k):.0%})")

# %%
# The same levels as regions you can use
# --------------------------------------
# `result.workspace()` turns the map into regions (page 11 samples from them). Each level is a region; they nest.
ws = result.workspace()
sizes = {name: len(ws.regions[name].positions) for name in ("reachable", "top_down", "hemisphere", "dexterous")}
print(sizes)
for outer, inner in (("reachable", "top_down"), ("top_down", "hemisphere"), ("hemisphere", "dexterous")):
    inside = ws.regions[outer].contains(ws.regions[inner].positions)
    assert inside.all(), f"{inner} must sit inside {outer}"
print("nested: every top-down point is reachable, every hemisphere point top-down, every dexterous point hemisphere")

# %%
# A level the set never tested is not claimed
# -------------------------------------------
# A Fibonacci set of approach directions has no direction exactly "down" and no rings around it, so top-down,
# hemisphere and dexterous cannot be judged from it: those levels are reported **not tested**, never 0 % or 100 %.
from robot_reach.generators import frames, orientations

fib = reach.OrientationSet.from_rotations(frames.frames_from_axis(-orientations.fibonacci_directions(24),
                                                                  orientations.rolls(4)))
fib_result = reach.analyze(arm, reach.ReachConfig(step=0.16, joint_cells=31), orientations=fib)
print("levels the Fibonacci set cannot judge:", [reach.LEVEL_NAMES[k] for k in fib_result.reach.untested_levels()])
print(fib_result.set_summary("bubble")["share_at_least"])

# %%
# Where each level is
# -------------------
# A slice through the base at y = 0, every point coloured by its best level.
import matplotlib.pyplot as plt

from robot_reach.codes import level_colors

colors = level_colors()
y0 = m.positions[np.argmin(np.abs(m.positions[:, 1])), 1]  # the grid layer nearest y = 0
row = np.isclose(m.positions[:, 1], y0)
fig, ax = plt.subplots(figsize=(6, 4.2))
for k in (0, 3, 4, 5, 6):
    pick = row & (levels == k)
    label = reach.LEVEL_NAMES.get(k, "nothing works")
    ax.scatter(m.positions[pick, 0], m.positions[pick, 2], s=60, marker="s", label=label,
               color=np.asarray(colors.get(k, (225, 225, 225))) / 255)
ax.set_aspect("equal"), ax.set_xlabel("x (m)"), ax.set_ylabel("z (m)")
ax.set_title("UR5e, slice y = 0: best level per point")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()

# %%
# The viewer
# ----------
# Coloured by level and cut open at y = 0, the same slice as the figure, in 3-D.
from robot_reach.embed import embed


def cut_open(viewer):
    viewer.g_cut.value = "y"
    viewer.g_cut_at.value = 0.0


embed(result, "09_levels", setup=cut_open)
