"""`robot_reach.generators` moved to its own package, `robot_geometry_utils` (Zach, 2026-12-06): this re-exports it.

    from robot_geometry_utils import frames, orientations, points      # the home now
    from robot_reach.generators import frames, orientations, points     # still works: the same modules

WHY a re-export and not a copy: one copy of the generators is the point of the move (docs/proposals/
api-layout-2026-12-06.md, P2 step 2). robot_reach depends on robot_geometry_utils (numpy only), never the reverse.
"""

import sys as _sys

from robot_geometry_utils import frames, orientations, points

# `import robot_reach.generators.frames` / `from robot_reach.generators.points import box_lattice` keep resolving
for _name, _module in (("frames", frames), ("orientations", orientations), ("points", points)):
    _sys.modules[f"{__name__}.{_name}"] = _module

__all__ = ["frames", "orientations", "points"]
