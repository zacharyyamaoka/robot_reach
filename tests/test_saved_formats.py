"""Saved results are readable forever: every file in tests/fixtures/saved/ was written by the PREVIOUS code
(robot_reach main @ 181c795, tests/fixtures/saved/build_saved.py, never rebuilt) and must load with today's, with the
numbers main read back from them (expected.json) unchanged."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import robot_reach as reach
from robot_reach.workspace import PoseSampler

SAVED = Path(__file__).parent / "fixtures" / "saved"
GOLDEN_V3 = Path(__file__).parent / "fixtures" / "golden" / "result_v3_ur5e"


@pytest.fixture(scope="module")
def expected():
    return json.loads((SAVED / "expected.json").read_text())


def test_fixtures_were_written_by_the_previous_formats(expected):
    assert expected["built_from"] == "181c795"
    assert json.loads((SAVED / "result_v3_sets" / "result.json").read_text())["schema"] == "robot_reach.result.v3"
    with np.load(SAVED / "rr.reach.npz", allow_pickle=False) as z:
        assert json.loads(bytes(z["meta"]).decode())["schema"] == "robot_reach.reach_map.v2"
    assert json.loads((SAVED / "region_v1.json").read_text())["schema"] == "robot_reach.region.v1"


def test_result_v3_with_point_sets_and_a_pose_set_loads_unchanged(expected, tmp_path):
    want = expected["result"]
    result = reach.load(SAVED / "result_v3_sets")
    m = result.reach
    assert (m.n_positions, m.n_orientations) == (want["bubble_positions"], want["bubble_orientations"])
    assert m.code_counts() == want["bubble_code_counts"]
    assert np.bincount(m.levels(), minlength=7).tolist() == want["bubble_levels"]
    assert result.summary()["reach"] == want["summary_reach"]
    for name, info in want["sets"].items():
        sm = result.points[name]
        assert (sm.n_positions, sm.n_orientations) == (info["positions"], info["orientations"])
        assert sm.code_counts() == info["code_counts"]
        assert result.point_set(name).kind == info["kind"]  # the 12-06 pose set reads back as a legacy "pose"
    # the upgrade path: a v3 config becomes a ReachConfig
    cfg = result.reach_config
    assert isinstance(cfg, reach.ReachConfig)
    assert cfg.n_fk == 1_000 and cfg.joint_axes == ((1, 2),)
    assert (cfg.orientation.tilt_step_deg, cfg.orientation.roll_step_deg) == (90.0, 90.0)
    assert len(cfg.orientation.build()) == want["bubble_orientations"]
    # re-saved, it is today's format and reads back the same
    again = reach.load(result.save(tmp_path / "v4"))
    assert json.loads((tmp_path / "v4" / "result.json").read_text())["schema"] == reach.analyze.__globals__["RESULT_SCHEMA"]
    assert again.reach.code_counts() == want["bubble_code_counts"] and again.reach_config == cfg
    assert again.point_set("pick/01").kind == "pose"


def test_the_pre_point_sets_golden_v3_still_loads():
    result = reach.load(GOLDEN_V3)
    assert result.reach is not None and result.point_sets == {}
    assert isinstance(result.reach_config, reach.ReachConfig)


def test_reach_map_v2_loads_with_its_codes_and_masks(expected):
    m = reach.ReachMap.load(SAVED / "rr.reach.npz")
    want = expected["rr"]
    assert (m.n_positions, m.n_orientations) == (want["positions"], want["orientations"])
    assert m.code_counts() == want["code_counts"]
    assert set(m.orientations.masks) == {"top_down", "hemisphere", "dexterous"}


def test_region_v1_spec_and_pose_sampler_v1_load(expected):
    result = reach.load(SAVED / "result_v3_sets")
    spec = json.loads((SAVED / "region_v1.json").read_text())
    region = result.workspace().from_spec(spec)
    assert (region.name, len(region), region.n_solutions) == (expected["region"]["region"], expected["region"]["grid_points"],
                                                               expected["region"]["ik_solutions"])
    sampler = PoseSampler.load(SAVED / "sampler_v1.npz")
    assert (len(sampler), len(sampler.q)) == (expected["sampler"]["poses"], expected["sampler"]["rows"])


def test_a_newer_or_foreign_schema_is_refused(tmp_path):
    import shutil

    folder = tmp_path / "future"
    shutil.copytree(SAVED / "result_v3_sets", folder)
    doc = json.loads((folder / "result.json").read_text())
    doc["schema"] = "robot_reach.result.v99"
    (folder / "result.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="newer"):
        reach.load(folder)
    doc["schema"] = "robot_reach/plane_map/1"
    (folder / "result.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="not a robot_reach result"):
        reach.load(folder)
