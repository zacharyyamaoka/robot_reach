"""robot_reach — BAM Reach v2.

    import robot_reach as reach
    from robot_reach.robots import ur5e

    result = reach.analyze(ur5e())     # compute once
    result.save("out/ur5e")            # the result log
    reach.load("out/ur5e").display()   # view it in viser, any time later
    reach.load("out/ur5e").workspace().dexterous.sample(3, rng)   # checked poses downstream

    config = reach.ReachConfig(step=0.05, orientation=reach.OrientationConfig(tilt_step_deg=30))   # how to compute
    result = reach.analyze(ur5e(), config)                               # recorded: result.reach_config

    from robot_reach import points     # named position sets x ONE orientation set: every orientation at every position
    result = reach.analyze(ur5e(), positions=[points.lattice("belt", belt, step=0.025), points.point("bin", xyz)],
                           orientations=reach.OrientationSet.sample(down=(0, 0, -1)))
    result.points["belt"].levels(); result.workspace("belt"); result.with_points(points.point("drop", xyz))

    reach.compare(["out/ur3e", "out/ur5e", "out/ur10e"]).display()   # finished analyses side by side (compare_viewer)

Add-ons (their own packages, importing this one; 2026-12-06): robot_placement (where to put the arm: placement,
mounting height) and robot_ready_pose (ready / rest poses, goals, the pick IK debugger). The point / orientation
generators and the PositionSet / OrientationSet types live in robot_geometry_utils (numpy only); both types are
re-exported here.
"""

import warnings as _warnings

from . import _moved, generators, points, schema
from .compare import Comparison, compare
from .analyze import ReachResult, analyze, load
from .arm import Arm, ArmMesh
from .codes import CODE_COLORS, CODE_LABELS, LEVEL_NAMES, Code
from .config import OrientationConfig, ReachConfig
from .joint_space import JointMap, JointRanges, joint_map, joint_ranges
from .orientations import OrientationSet
from .points import PositionSet
from .reach import ReachMap, checked_inverse, reach_map
from .sampling import Box, Cylinder, FKCloud, fk_cloud
from .workspace import NearestPose, PoseSampler, PoseSamples, ReachableWorkspace, Regions, WorkspaceRegion

_moved.install()  # `import robot_reach.placement` etc. say where they went (robot_placement, robot_ready_pose)

__all__ = [
    "Arm",
    "ArmMesh",
    "Box",
    "Code",
    "Cylinder",
    "NearestPose",
    "PoseSampler",
    "PoseSamples",
    "ReachableWorkspace",
    "Regions",
    "WorkspaceRegion",
    "CODE_COLORS",
    "CODE_LABELS",
    "FKCloud",
    "JointMap",
    "JointRanges",
    "LEVEL_NAMES",
    "OrientationConfig",
    "OrientationSet",
    "PositionSet",
    "ReachConfig",
    "ReachMap",
    "fk_cloud",
    "joint_map",
    "joint_ranges",
    "reach_map",
    "checked_inverse",
    "generators",
    "Comparison",
    "compare",
    "points",
    "schema",
    "ReachResult",
    "analyze",
    "load",
]


def __getattr__(name: str):
    if name == "PointSet":  # renamed 2026-12-06; the alias goes after one release
        _warnings.warn("robot_reach.PointSet is now robot_reach.PositionSet (2026-12-06); the alias goes after one release",
                       DeprecationWarning, stacklevel=2)
        return PositionSet
    raise AttributeError(f"module 'robot_reach' has no attribute {name!r}")
