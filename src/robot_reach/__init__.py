"""robot_reach — BAM Reach v2.

    import robot_reach as reach
    from robot_reach.robots import ur5e

    result = reach.analyze(ur5e())     # compute once
    result.save("out/ur5e")            # the result log
    reach.load("out/ur5e").display()   # view it in viser, any time later
    reach.load("out/ur5e").workspace().dexterous.sample(3, rng)   # checked poses downstream

    from robot_reach import points     # named point sets: generators -> PointSet -> one analysis
    result = reach.analyze(ur5e(), points=[points.lattice("belt", belt, step=0.025), points.pose("pick/01", T)])
    result.points["belt"].levels(); result.workspace("belt"); result.with_points(points.point("bin", xyz))

    reach.compare(["out/ur3e", "out/ur5e", "out/ur10e"]).display()   # finished analyses side by side (compare_viewer)
"""

from . import generators, points
from .compare import Comparison, compare
from .analyze import ReachResult, analyze, load
from .arm import Arm, ArmMesh
from .codes import CODE_COLORS, CODE_LABELS, LEVEL_NAMES, Code
from .joint_space import JointMap, JointRanges, joint_map, joint_ranges
from .orientations import OrientationSet
from .points import PointSet
from .reach import ReachMap, checked_inverse, reach_map
from .sampling import Box, Cylinder, FKCloud, fk_cloud
from .workspace import NearestPose, PoseSampler, PoseSamples, ReachableWorkspace, Regions, WorkspaceRegion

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
    "OrientationSet",
    "PointSet",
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
    "ReachResult",
    "analyze",
    "load",
]
