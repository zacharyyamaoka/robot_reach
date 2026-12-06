"""Named point sets (docs/proposals/point-sets-2026-12-06.md, option B): generators make PointSets, `analyze(points=)`
checks them all with one engine and one orientation set, `with_points` returns a new result, each set saves as
`sets/<name>.reach.npz`, and a folder saved before point sets still loads."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import robot_reach as rr
from robot_reach import points
from robot_reach.robots import shoulder3, ur5e

OLD = Path(__file__).parent / "fixtures" / "golden" / "result_v3_ur5e"  # saved by main @ ec659fe, before point sets
COARSE = dict(steps_across=5, n_fk=2_000, joint_cells=11)


def down(xyz, yaw_deg=0.0):
    yaw = np.radians(yaw_deg)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(yaw), np.sin(yaw), 0.0], [np.sin(yaw), -np.cos(yaw), 0.0], [0.0, 0.0, -1.0]]
    T[:3, 3] = xyz
    return T


BELT = rr.Box(center=(0.60, 0.0, 0.10), size=(0.3, 0.4, 0.1))


@pytest.fixture(scope="module")
def result():
    return rr.analyze(ur5e(), **COARSE, points=[
        points.lattice("belt", BELT, step=0.05),
        points.point("drop_bin", (0.30, -0.45, 0.30)),
        *points.poses("pick", [down((0.5, 0.0, 0.15)), down((1.2, 0.0, 0.1))]),
    ])


def test_bubble_generator_is_analyzes_grid_bit_for_bit():
    arm = ur5e()
    made = points.bubble(arm, steps_across=5, n_fk=2_000)
    plain = rr.analyze(arm, **COARSE)
    assert np.array_equal(made.positions, plain.reach.positions)
    assert made.step == pytest.approx(plain.config["step"])
    again = rr.analyze(arm, **COARSE, points=[points.bubble(arm, steps_across=5, n_fk=2_000)])  # the bubble IS step 2
    assert np.array_equal(again.reach.positions, plain.reach.positions)
    assert again.config["settings"] == plain.config["settings"]
    assert list(again.points) == ["bubble"]


def test_every_set_is_one_reach_map_with_the_shared_orientations(result):
    assert list(result.points) == ["bubble", "belt", "drop_bin", "pick/01", "pick/02"]
    shared = result.reach.orientations
    for name in ("belt", "drop_bin"):
        assert result.points[name].orientations is shared  # fair: the same 132 orientations everywhere
    assert result.points["belt"].n_positions == len(BELT.grid(0.05))
    assert result.points["pick/01"].n_orientations == 1 and result.point_set("pick/01").kind == "pose"
    # a pose set is exactly a direct one-target reach map
    direct = rr.reach_map(ur5e(), [(0.5, 0.0, 0.15)], result.point_set("pick/01").orientations, singular_tol=0.01,
                          w_ref=result.config["w_ref"])
    assert np.array_equal(direct.code, result.points["pick/01"].code)
    summary = result.summary()["point_sets"]
    assert summary["pick/01"]["reachable"] and summary["pick/01"]["ik_solutions"] == 8
    assert not summary["pick/02"]["reachable"] and summary["pick/02"]["codes"] == {"NO_SOLUTION": 8}
    assert set(summary["belt"]["share_at_least"]) == {"reachable", "top-down", "hemisphere", "dexterous"}


def test_with_points_returns_a_new_result_and_add_points_is_its_alias(result):
    before = list(result.points)
    more = result.with_points(points.point("bin2", (0.3, 0.45, 0.3)))
    assert list(result.points) == before  # untouched
    assert list(more.points) == before + ["bin2"]
    alias = result.add_points(points.lattice("belt", BELT, step=0.1))  # same name: replaced, in a new result
    assert alias.points["belt"].n_positions == len(BELT.grid(0.1)) and result.points["belt"].n_positions == len(BELT.grid(0.05))
    with pytest.raises(ValueError, match="own grid"):
        result.with_points(points.point("bubble", (0.3, 0, 0.3)))


def test_any_set_is_the_downstream_workspace(result):
    ws = result.workspace("belt")
    assert ws.voxel_size == pytest.approx(0.05)
    pairs = ws.top_down.only(elbow="up").sample_pairs(3, np.random.default_rng(0))
    assert pairs.pose.shape == (3, 2, 4, 4)
    assert np.allclose(pairs.pose[..., 2, 2], -1.0)  # top-down: the tool's +Z straight down
    with pytest.raises(KeyError):
        result.workspace("nope")


def test_save_load_round_trip_writes_sets_files(result, tmp_path):
    folder = result.save(tmp_path / "ur5e")
    files = sorted(p.relative_to(folder).as_posix() for p in (folder / "sets").rglob("*.npz"))
    assert files == ["sets/belt.reach.npz", "sets/drop_bin.reach.npz", "sets/pick/01.reach.npz", "sets/pick/02.reach.npz"]
    doc = json.loads((folder / "result.json").read_text())
    assert doc["schema"] == "robot_reach.result.v3"  # additive: the existing files did not change layout
    assert [e["name"] for e in doc["point_sets"]] == ["belt", "drop_bin", "pick/01", "pick/02"]
    again = rr.load(folder)
    assert list(again.points) == list(result.points)
    for name in result.set_maps:
        assert np.array_equal(again.points[name].code, result.points[name].code)
        assert again.point_set(name).source == result.point_set(name).source
    assert again.point_set("pick/01").kind == "pose" and again.point_set("belt").step == pytest.approx(0.05)
    # re-saving with fewer sets drops the old files, so the folder matches its index
    fewer = rr.ReachResult(**{**again.__dict__, "point_sets": {"belt": again.point_sets["belt"]}, "set_maps": {"belt": again.set_maps["belt"]}})
    fewer.save(folder)
    assert sorted(p.name for p in (folder / "sets").rglob("*.npz")) == ["belt.reach.npz"]


def test_a_result_saved_before_point_sets_still_loads(tmp_path):
    doc = json.loads((OLD / "result.json").read_text())
    assert "point_sets" not in doc and doc["schema"] == "robot_reach.result.v3"
    old = rr.load(OLD)
    assert list(old.points) == ["bubble"] and old.point_sets == {}
    assert old.summary()["reach"]["points_by_level"] == {k: v for k, v in doc["summary"]["reach"]["points_by_level"].items()}
    assert old.reach.code_counts() == doc["summary"]["reach"]["branch_codes"]
    more = old.with_points(points.point("drop_bin", (0.30, -0.45, 0.30)))  # the arm rebuilt from its factory
    copy = more.save(tmp_path / "old_plus")
    assert rr.load(copy).points["drop_bin"].n_orientations == old.reach.n_orientations
    shutil.rmtree(tmp_path / "old_plus")


def test_only_a_pose_brings_its_own_orientations_and_names_are_paths():
    one = rr.OrientationSet.sample(tilt_step_deg=90, n_rolls=1)
    with pytest.raises(ValueError, match="different|another"):
        points.PointSet("belt", np.zeros((4, 3)), {}, one)
    for bad in ("", "../x", "a//b", ".hidden", " a", "a\\b"):
        with pytest.raises(ValueError):
            points.check_name(bad)
    assert points.check_name("pick/01") == "pick/01"
    with pytest.raises(ValueError, match="unique"):
        points.flatten([points.point("a", (0, 0, 0)), [points.point("a", (1, 0, 0))]])


def test_position_arm_sets_have_no_orientation_levels():
    r = rr.analyze(shoulder3(), steps_across=6, n_fk=2_000, joint_cells=11, points=[points.point("p", (0.3, 0.0, 0.2))])
    assert r.points["p"].task == "position"
    assert r.set_summary("p")["share_at_least"] == {"reachable": 1.0}


def test_named_poses_and_interests_are_read_duck_typed():
    arm = ur5e()
    q = np.array([0.0, -1.2, 1.4, -1.77, -1.57, 0.0])
    joint_pose = SimpleNamespace(name="ready", joint_names=arm.joint_names, positions=q, tool_pose=None)
    cartesian = SimpleNamespace(name="above", joint_names=(), positions=(), tool_pose=SimpleNamespace(to_matrix=lambda: down((0.5, 0.1, 0.3))))
    sets = points.from_named_poses([joint_pose, cartesian], arm)
    assert [s.name for s in sets] == ["named/ready", "named/above"]
    assert np.allclose(sets[0].positions[0], arm.forward(q[None])[0][0, :3, 3])
    r = rr.analyze(arm, **COARSE, points=sets)
    assert r.set_summary("named/ready")["reachable"]  # FK of its own joints: reachable, re-checked

    poi = SimpleNamespace(name="bin", parent="world", xyz=(0.3, -0.4, 0.3), rpy=(np.pi, 0.0, 0.0), radius=0.02)
    roi = SimpleNamespace(name="belt", parent="world", xyz=(0.6, 0.0, 0.1), rpy=(0.0, 0.0, np.pi / 2), size=(0.4, 0.2, 0.1))
    base_from_world = np.eye(4)
    base_from_world[:3, 3] = (0.0, 0.0, -0.1)
    made = points.from_interests(SimpleNamespace(interests=(poi, roi)), {"world": base_from_world}, step=0.1)
    assert made[0].kind == "points" and np.allclose(made[0].positions, [[0.3, -0.4, 0.2]])
    assert made[1].source["generator"] == "lattice" and made[1].source["interest"] == "belt"
    assert np.allclose(made[1].positions.mean(0), (0.6, 0.0, 0.0))
    assert np.ptp(made[1].positions[:, 0]) == pytest.approx(0.2)  # yawed 90°: the 0.2 m side now runs along x
    as_pose = points.from_interests([poi], base_from_world, as_pose=True)[0]
    assert as_pose.kind == "pose" and np.allclose(as_pose.orientations.R[0][:, 2], (0.0, 0.0, -1.0))
    with pytest.raises(ValueError, match="parent"):
        points.from_interests([poi], {"table": np.eye(4)})

