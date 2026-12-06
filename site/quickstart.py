"""The landing page's quickstart: load a robot -> its workspace -> sample it (placing it: robot_placement). build_site.py shows this file
verbatim and, with --run, re-executes it and shows the printed output beside it (site/quickstart.out)."""

import numpy as np

import robot_reach as reach
from robot_reach.robots import ur5e

# 1. Load a robot: its kinematics are FK + IK (or reach.urdf.arm_from_description(description, "tool"))
result = reach.analyze(ur5e())
result.save("out/quickstart_ur5e")  # plain npz + json; reach.load("out/quickstart_ur5e").display() opens it live in viser

# 2. Its workspace: named regions, nested, every IK answer already re-checked by FK
ws = result.workspace()
print({name: len(region) for name, region in ws.regions.items()}, "grid points")

# 3. Sample: poses the arm reaches, with the joint angles that reach them
belt = reach.Box(center=(0.45, 0.0, 0.05), size=(0.30, 0.40, 0.10))
picks = ws.top_down.inside(belt).only(elbow="up").sample(3, np.random.default_rng(0))
for i in range(3):
    print("target (m):", picks.pose[i, :3, 3].round(3), "| q (deg):", np.rad2deg(picks.q[i]).round(1),
          "|", picks.configuration_name(i))
