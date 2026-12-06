"""The purity contract (robot_geometry_utils/__init__.py) as a ruler that can fail."""

from __future__ import annotations

import shutil
from pathlib import Path

import purity
import robot_geometry_utils

PACKAGE = Path(robot_geometry_utils.__file__).parent


def test_the_package_is_pure():
    assert purity.violations(PACKAGE) == []


def test_the_purity_ruler_goes_red(tmp_path):
    mutant = tmp_path / "robot_geometry_utils"
    shutil.copytree(PACKAGE, mutant, ignore=shutil.ignore_patterns("__pycache__"))
    planted = mutant / "points.py"
    planted.write_text(planted.read_text().replace("import numpy as np\n", "import json\nimport numpy as np\nfrom ..arm import Arm\n", 1).replace(
        "    pose = np.asarray(pose, float)\n", "    print('posing')\n    points[0] = 0.0\n    pose = np.asarray(pose, float)\n", 1))
    found = purity.violations(mutant)
    assert len(found) == 4, found  # json, ..arm, print, a write into an argument
    assert any("..arm" in line for line in found)


def test_the_package_imports_nothing_but_numpy():
    """The strongest guard: in a fresh interpreter, importing the package pulls in no robot_* package, viser or matplotlib."""
    import subprocess
    import sys

    code = ("import sys, robot_geometry_utils; bad = sorted(m for m in sys.modules if m.split('.')[0] in "
            "{'robot_reach', 'robot_msgs', 'viser', 'matplotlib', 'scipy'}); print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]", out
