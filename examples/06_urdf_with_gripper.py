"""
06 · A URDF with a gripper: the reach of the fingers
====================================================

Any URDF works: FK is read from it (stdlib XML + numpy), and without a closed-form IK a batched damped-least-squares
IK runs from 8 seeds per target and keeps the distinct branches. Here: the UR5e's stock URDF (Universal Robots' ROS 2
description) with a Robotiq 2F-85 bolted to its flange and a `tcp` link 0.150 m along the gripper, mid finger pad.
The reach is of that TCP: the fingers', not the flange's. The meshes come along, so the viewer draws the real arm.

The URDFs and meshes are downloaded from robotdescription.com's gallery (the same builds `robot_reach.examples` reads
from disk), once, into a cache folder.
"""

# %%
# Fetch the two URDFs and their meshes
# ------------------------------------
import re
import urllib.request
from pathlib import Path

GALLERY = "https://robotdescription.com/gallery/data"
CACHE = Path.home() / ".cache" / "robot_reach" / "urdf"


def download(url: str) -> bytes:
    # a plain client name: the site refuses Python's default one
    request = urllib.request.Request(url, headers={"User-Agent": "robot_reach-docs/0.1"})
    return urllib.request.urlopen(request, timeout=60).read()


def fetch(robot: str) -> Path:
    """<CACHE>/<robot>/robot.urdf plus every mesh it names (package://pkg/... -> assets/pkg/...)."""
    folder = CACHE / robot
    urdf = folder / "robot.urdf"
    if not urdf.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urdf.write_bytes(download(f"{GALLERY}/{robot}/robot.urdf"))
    for ref in sorted(set(re.findall(r'filename="package://([^"]+)"', urdf.read_text()))):
        mesh = folder / "assets" / ref
        if not mesh.exists():
            mesh.parent.mkdir(parents=True, exist_ok=True)
            mesh.write_bytes(download(f"{GALLERY}/{robot}/assets/{ref}"))
    return urdf


ur5e_urdf = fetch("ur5e")
gripper_urdf = fetch("robotiq_2f85")
print(ur5e_urdf.name, "and", gripper_urdf.name, "with", len(list(CACHE.rglob("*.*"))) - 2, "mesh files")

# %%
# Every chain in the URDF
# -----------------------
# `chains` lists every base -> tip chain that moves; `arm_from_urdf` builds an `Arm` for one of them.
from robot_reach.examples import compose_ur5e_2f85
from robot_reach.urdf import chains

robot = compose_ur5e_2f85(CACHE / "composed", ur5e_urdf, gripper_urdf)  # the gripper on tool0, a tcp link 0.150 m out
for base, tip, dof in chains(robot):
    print(f"{base} -> {tip}: {dof} DOF")

# %%
# The analysis of the TCP
# -----------------------
# `analyze_chains` with `meshes=True` reads every link's visual and collision geometry. A coarse grid (9 steps across)
# because numeric IK is ~0.4 ms per target per seed; pass `ik=` when you have a closed form (page 05 is ~4x faster).
import robot_reach as reach
from robot_reach.urdf import analyze_chains

(result,) = analyze_chains(robot, ["tcp"], arm_kw={"meshes": True, "name": "ur5e_2f85"},
                           config=reach.ReachConfig(steps_across=9, joint_cells=31)).values()
summary = result.summary()["reach"]
print(f"{summary['positions']} positions x {summary['orientations']} orientations, "
      f"{summary['ok_solutions']:,} verified solutions, up to {summary['max_solutions_at_one_pose']} per pose")
print("mesh parts:", len(result.arm.meshes))

# %%
# Which joint angles the fingers' reach uses
# ------------------------------------------
# One histogram per joint: the share of working IK solutions at each angle; the grey band is the URDF's limits.
from robot_reach.plots import figure

fig = figure(result, "joint ranges")

# %%
# The viewer
# ----------
# The arm drawn from its meshes, its map coloured by workspace level; a point in front of it clicked and its IK
# solutions stepped: the fingers stay on the target, the arm folds around them.
from robot_reach.embed import embed

embed(result, "06_ur5e_2f85", select=(0.45, 0.0, 0.25), walk=3)
