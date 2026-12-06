"""The landing page's types + functions diagram (site/system_diagram.py) names only what the package has.

site/build_site.py refuses to build on the same check; this keeps a rename from waiting for the next page build."""

import ast
import dataclasses
import importlib.util
import sys
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1] / "site"


@pytest.fixture(scope="module")
def sd():
    spec = importlib.util.spec_from_file_location("system_diagram", SITE / "system_diagram.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["system_diagram"] = mod  # WHY: dataclasses resolve their annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_every_name_in_the_diagram_exists_in_the_code(sd):
    assert sd.check() == []


def test_the_check_can_fail(sd):
    """A renamed function, a wrong return type and a keyword the function does not take must each be caught."""
    lane = sd.OUTER.lanes[0]
    analyze_edge = lane.steps[1]
    renamed = dataclasses.replace(analyze_edge, ref="robot_reach.analyze.analyse")
    wrong_box = dataclasses.replace(lane.steps[0], dst="result")  # arm_from_description makes an Arm, not a ReachResult
    bad_kw = dataclasses.replace(analyze_edge, code="reach.analyze(arm, resolution=0.1)")
    for edge, where in ((renamed, 1), (wrong_box, 0), (bad_kw, 1)):
        steps = list(lane.steps)
        steps[where] = edge
        broken = dataclasses.replace(sd.OUTER, lanes=(dataclasses.replace(lane, steps=tuple(steps)),), node_map={})
        assert sd.check((broken,)), f"not caught: {edge}"
    wrong_type = dataclasses.replace(sd.OUTER, nodes=tuple(dataclasses.replace(n, label="Robot") if n.id == "arm" else n
                                                          for n in sd.OUTER.nodes), lanes=(lane,), node_map={})
    assert any("Robot" in p for p in sd.check((wrong_type,)))


def test_pseudo_code_is_python(sd):
    for d in sd.DIAGRAMS:
        ast.parse(sd.pseudo_code(d).replace(", ...)", ")"))


def test_svg_has_every_box_and_arrow(sd):
    for d in sd.DIAGRAMS:
        for mode in ("wide", "narrow"):
            svg = sd.svg(d, mode)
            edges = [e for lane in d.lanes for e in lane.steps]
            boxes = {e.dst for e in edges} | {d.lanes[0].steps[0].src} | {e.side for e in edges if e.side}
            assert svg.count('class="sd-node') == len(boxes)
            assert svg.count('class="sd-a"') == sum(len(lane.steps) for lane in d.lanes) + sum(
                1 for lane in d.lanes for e in lane.steps if e.side)
