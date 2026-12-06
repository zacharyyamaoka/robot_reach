"""
07 · ReachConfig: voxel step, orientation steps, the down direction
===================================================================

`analyze(arm)` used defaults so far. `ReachConfig` is HOW to compute, one frozen value recorded with the result:
the voxel step of the grid of positions, the orientation set's recipe (tilt rings every `tilt_step_deg` away from
`down`, a roll every `roll_step_deg`), and `down` itself, the direction that defines top-down and hemisphere.
This page changes one knob at a time on the UR5e and reads what it costs and what it changes.
"""

# %%
# One knob at a time
# ------------------
# `config.replace(...)` is a copy with fields changed (`orientation` may be a dict of its own fields).
import time

import numpy as np

import robot_reach as reach
from robot_reach.robots import ur5e

arm = ur5e()
# 16 cm voxels and a roll every 90°: coarse, so this page builds in seconds (the default grid is 18 steps across the
# reach, ~10 cm on a UR5e, and 132 orientations)
base = reach.ReachConfig(step=0.16, joint_cells=31, orientation=reach.OrientationConfig(roll_step_deg=90))
configs = {
    "16 cm voxels, tilt 45° / roll 90° steps": base,
    "12 cm voxels": base.replace(step=0.12),
    "tilt 90° / roll 120° steps": base.replace(orientation={"tilt_step_deg": 90, "roll_step_deg": 120}),
    "down = +x (a shelf: approach sideways)": base.replace(orientation={"down": (1.0, 0.0, 0.0)}),
}
results = {}
print(f"{'config':40s} {'positions':>9s} {'orients':>7s} {'targets':>8s} {'time':>6s}  top-down  dexterous")
for name, config in configs.items():
    t0 = time.perf_counter()
    results[name] = result = reach.analyze(arm, config)
    m = result.reach
    levels = m.levels()
    print(f"{name:40s} {m.n_positions:9d} {m.n_orientations:7d} {m.n_positions * m.n_orientations:8d} "
          f"{time.perf_counter() - t0:5.1f}s  {np.mean(levels >= 4):8.0%}  {np.mean(levels >= 6):9.0%}")

# %%
# The orientation set
# -------------------
# `config.orientation.build()` is the `OrientationSet` every position is asked: here the tool's approach axis of each
# orientation (rolls about that axis overlap). With `down = +x` the same rings tilt away from +x instead.
import matplotlib.pyplot as plt

fig = plt.figure(figsize=(9, 3.4))
for k, name in enumerate(("16 cm voxels, tilt 45° / roll 90° steps", "tilt 90° / roll 120° steps",
                          "down = +x (a shelf: approach sideways)")):
    oset = configs[name].orientation.build()
    approach = oset.R[:, :, 2]
    ax = fig.add_subplot(1, 3, k + 1, projection="3d")
    ax.quiver(0, 0, 0, approach[:, 0], approach[:, 1], approach[:, 2], length=1.0, color="#0f4c81", linewidth=0.8)
    ax.set_title(f"{name}\n{len(oset.R)} orientations", fontsize=8)
    ax.set_xlim(-1, 1), ax.set_ylim(-1, 1), ax.set_zlim(-1, 1)
    ax.set_xticks([]), ax.set_yticks([]), ax.set_zticks([])
fig.tight_layout()

# %%
# What is recorded
# ----------------
# The config travels with the result (`result.reach_config`, saved in result.json), so a map always says how it was made.
side = results["down = +x (a shelf: approach sideways)"]
print(side.reach_config.orientation)
assert side.reach_config == configs["down = +x (a shelf: approach sideways)"]

# %%
# The viewer
# ----------
# The sideways map, coloured by level: "top-down" now means "straight along +x", so the points where the tool can
# push straight into a shelf at any roll.
from robot_reach.embed import embed

embed(side, "07_down_plus_x")
