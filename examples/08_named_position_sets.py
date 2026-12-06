"""
08 · Named position sets: the bubble, a dense box, a point
==========================================================

The grid so far (the **bubble**: the FK cloud's fitted lattice) is one `PositionSet`. You can name more: a dense
lattice over the belt you pick from, a single drop point. Every set is asked the analysis' ONE orientation set (a
different orientation set is a different analysis), goes through the same re-checks, and gets its own `ReachMap`.
Why bother: at the edge of reach the coarse bubble's nearest voxel and a dense set disagree.
"""

# %%
# Three named sets, one orientation set
# -------------------------------------
import numpy as np

import robot_reach as reach
from robot_reach import points
from robot_reach.robots import ur5e

arm = ur5e()
config = reach.ReachConfig(steps_across=12, joint_cells=31, orientation=reach.OrientationConfig(roll_step_deg=90))
belt = reach.Box(center=(0.80, 0.0, 0.0), size=(0.20, 0.50, 0.10))  # at the edge of reach
result = reach.analyze(arm, config, positions=[
    points.lattice("belt", belt, step=0.025),       # 2.5 cm: a sixth of the bubble's 16 cm voxel
    points.point("drop_bin", (0.30, -0.45, 0.30)),  # one position
])
print(f"one orientation set: {result.reach.n_orientations} orientations, asked at every position of every set")
for name, m in result.points.items():
    print(f"{name:9s} {m.n_positions:5d} positions   step {result.point_set(name).step or float('nan'):.3f} m   "
          f"share by level (>=): {result.set_summary(name)['share_at_least']}")

# %%
# The coarse bubble vs the dense belt
# -----------------------------------
# For every belt position, the level its nearest bubble voxel claims vs the level the belt itself found.
dense = result.points["belt"]
bubble = result.reach
nearest = np.argmin(np.linalg.norm(dense.positions[:, None, :] - bubble.positions[None, :, :], axis=2), axis=1)
claimed, found = bubble.levels()[nearest] >= 4, dense.levels() >= 4  # top-down or better
print(f"top-down at {found.mean():.0%} of the belt; the bubble's nearest voxel claims {claimed.mean():.0%}")
print(f"they disagree on {np.mean(claimed != found):.0%} of the belt "
      f"(bubble says yes, belt no: {np.mean(claimed & ~found):.0%}; bubble no, belt yes: {np.mean(~claimed & found):.0%})")

import matplotlib.pyplot as plt

top = np.isclose(dense.positions[:, 2], dense.positions[:, 2].max())  # the belt's top layer
fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.2), sharey=True)
for ax, (title, mask) in zip(axes, (("the bubble's nearest voxel says", claimed), ("the dense belt finds", found))):
    ax.scatter(dense.positions[top, 0], dense.positions[top, 1], s=22, marker="s",
               c=np.where(mask[top], "#0f4c81", "#d9e2ec"))
    ax.set_title(f"{title}\n(blue = top-down works)", fontsize=9)
    ax.set_aspect("equal"), ax.set_xlabel("x (m)")
axes[0].set_ylabel("y (m)")
fig.suptitle("Belt top layer at the edge of reach", fontsize=10)
fig.tight_layout()

# %%
# Add a set later
# ---------------
# `with_points` asks only the new set and returns a NEW result; the old one is unchanged.
more = result.with_points(points.point("drop_bin_2", (0.30, 0.45, 0.30)))
print(sorted(more.points), "| the original still has", sorted(result.points))
print("drop_bin_2: IK solutions over every orientation:", int(more.points["drop_bin_2"].n_solutions.sum()))

# %%
# The viewer
# ----------
# Every set has a checkbox in the Points panel and is drawn at its own voxel size. The scene starts with the bubble and
# the belt together, then the bubble is hidden: the belt alone, 2.5 cm cubes, coloured by level.
from robot_reach.embed import embed


def belt_alone(viewer, rec):
    viewer.g_sets["bubble"].value = False
    rec.pause(3.0)
    viewer.g_sets["bubble"].value = True


embed(result, "08_position_sets", story=belt_alone)
