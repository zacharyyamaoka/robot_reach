"""Can my arm reach these points and poses?

The first question anyone has, answered from a map computed once: a few named points (can the hand get there at
all, and how well?), a named pose (this exact orientation?), and the exact IK when the grid is not enough.
"""

# %% Load a saved workspace | Computed once by rr.analyze(ur5e()) and saved; every question below reads this map.
import numpy as np

import robot_reach as rr

result = rr.load("out/ur5e")
ws = result.workspace()
{name: len(region) for name, region in ws.regions.items()}

# %% Named points | One answer per point and per workspace level: reachable ⊃ top down ⊃ hemisphere ⊃ dexterous.
points = {"bin A": (0.45, -0.25, 0.05), "bin B": (0.45, 0.25, 0.05), "shelf": (0.10, 0.55, 0.70), "too far": (1.10, 0.0, 0.20)}

for name, xyz in points.items():
    levels = [level for level in ("reachable", "top_down", "hemisphere", "dexterous") if ws.regions[level].contains(xyz)[0]]
    print(f"{name:8s} {levels[-1] if levels else 'unreachable'}")

# %% A named pose | Straight down over bin A: the closest pose the map holds, its error and which IK configuration.
pick = np.eye(4)
pick[:3, :3] = np.diag([1.0, -1.0, -1.0])
pick[:3, 3] = points["bin A"]

near = ws.reachable.nearest_ok_pose(pick)
print(f"{near.distance_m * 1000:.0f} mm and {near.angle_deg:.0f}° from the target · {near.configuration}")

# %% Exactly, off the grid | arm.inverse gives every branch; arm.check re-judges each one (limits, FK round trip, singular).
q, code = result.arm.inverse(pick[None])
checked = result.arm.check(q[0][np.isfinite(q[0]).all(axis=1)])

[rr.Code(int(c)).name for c in checked]
