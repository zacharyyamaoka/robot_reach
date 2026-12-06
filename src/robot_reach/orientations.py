"""One shared orientation set, from which every workspace kind is a mask: `OrientationSet`.

The type lives in `robot_geometry_utils` (Zach, 2026-12-06: "Pure numpy things with typed boundaries… OrientationSet —
the reach analysis takes in a PositionSet and an OrientationSet"); robot_reach re-exports it here and as
`robot_reach.OrientationSet`, the same class. Its docstring (robot_geometry_utils/sets.py) holds the WHYs: the down
direction lives on the set, its masks are computed once, top-down is "not tested" when the set has no orientation along
`down`, and one set is crossed with every position.

A different orientation set is a different analysis: `reach.analyze(arm, orientations=...)`.
"""

from __future__ import annotations

from robot_geometry_utils.sets import DOWN, SUBSETS, TOP_DOWN_TOL, OrientationSet, default_subsets

__all__ = ["DOWN", "SUBSETS", "TOP_DOWN_TOL", "OrientationSet", "default_subsets"]
