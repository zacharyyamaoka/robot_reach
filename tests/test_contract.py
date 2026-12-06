"""The core contract (lane A, 2026-12-06): typed inputs (PositionSet x OrientationSet), the down direction on the
OrientationSet, a ReachConfig payload, failure codes from robot_msgs, and one schema-string convention."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from robot_msgs.manipulation import IKFailure

import robot_reach as reach
from robot_reach import codes, points, schema
from robot_reach.codes import Code
from robot_reach.robots import rr, shoulder3, ur5e


# ============================================================================== 4. failure codes from robot_msgs
def test_every_failure_code_is_one_robot_msgs_ikfailure_member_one_to_one():
    """robot_msgs is the vocabulary: every robot_reach failure code IS an `IKFailure` (a 1:1 table, both ways), and
    each one is reachable under its robot_msgs name (`Code.UNREACHABLE is Code.NO_SOLUTION`)."""
    failures = [c for c in Code if c not in codes.NOT_FAILURES]
    table = codes.FAILURES
    assert set(table) == set(failures)  # every failure code mapped, nothing else
    assert len(set(table.values())) == len(table)  # injective: no two codes share a robot_msgs member
    for code, failure in table.items():
        assert isinstance(failure, IKFailure)
        assert code.failure is failure
        assert Code.from_failure(failure) is code
        assert Code[failure.name] is code  # the robot_msgs name is an alias member of the same int
    assert Code.OK.failure is None and Code.PAD.failure is None and Code.EXCLUDED.failure is None
    with pytest.raises(ValueError, match="no robot_reach code"):
        Code.from_failure(IKFailure.TIMED_OUT)  # a solver-side failure robot_reach never produces


def test_saved_code_ints_and_names_still_parse():
    """Ints are what *.reach.npz stores (unchanged since reach_map.v1); names are what summaries store."""
    assert [int(c) for c in (Code.PAD, Code.OK, Code.NO_SOLUTION, Code.FK_FAIL, Code.EXCLUDED)] == [-1, 0, 1, 7, 10]
    assert Code.parse("NO_SOLUTION") is Code.parse("UNREACHABLE") is Code.parse("unreachable") is Code.parse(1) is Code.NO_SOLUTION
    assert Code.parse("linkage_non_closure") is Code.FK_FAIL
    assert Code.parse("ENVIRONMENT_COLLISION") is Code.parse("scene_collision") is Code.ENVIRONMENT_COLLISION
    with pytest.raises(ValueError):
        Code.parse("nonsense")


# ============================================================================== 5. one schema-string convention
def test_one_schema_convention_with_explicit_upgrades():
    assert schema.name("result", 4) == "robot_reach.result.v4"
    assert schema.parse("robot_reach.reach_map.v2") == ("reach_map", 2)
    assert schema.version_of("robot_reach.result.v1", "result", current=4) == 1
    with pytest.raises(ValueError, match="newer"):
        schema.version_of("robot_reach.result.v9", "result", current=4)
    with pytest.raises(ValueError, match="not a robot_reach result"):
        schema.version_of("robot_reach.reach_map.v2", "result", current=4)
    import importlib

    analyze_mod, reach_mod, workspace = (importlib.import_module(f"robot_reach.{m}") for m in ("analyze", "reach", "workspace"))
    for current in (analyze_mod.RESULT_SCHEMA, reach_mod.SCHEMA, workspace.SCHEMA, workspace.SAMPLER_SCHEMA):
        kind, version = schema.parse(current)
        assert current == schema.name(kind, version)


# ============================================================================== 2. down lives on the OrientationSet
def test_down_direction_and_masks_live_on_the_orientation_set():
    o = reach.OrientationSet.sample(down=(0.0, 0.0, -1.0), tilt_step_deg=45, n_rolls=6)
    assert np.allclose(o.down, (0, 0, -1)) and np.allclose(o.down, o.approach)
    masks = o.masks
    assert set(masks) == {"top_down", "hemisphere", "dexterous"}
    assert masks["top_down"].sum() == 6 and masks["hemisphere"].sum() == 90 and masks["dexterous"].all()
    assert o.masks is masks  # computed once per set, never re-derived per call
    for m in masks.values():
        assert not m.flags.writeable  # nobody edits a set's subsets behind its back
    cone = reach.OrientationSet.sample(down=(0.0, 0.0, -1.0), max_tilt_deg=45)
    sideways = reach.OrientationSet.from_rotations(cone.R, down=(1.0, 0.0, 0.0))
    assert np.allclose(sideways.down, (1, 0, 0)) and not sideways.tested("top_down")  # no orientation along +x
    assert cone.tested("top_down") and reach.OrientationSet.from_rotations(cone.R, down=cone.down).tested("top_down")


# ============================================================================== 1. typed inputs
def test_position_set_is_the_type_and_point_set_a_deprecated_alias():
    s = reach.PositionSet("belt", np.zeros((4, 3)))
    assert s.kind == "points" and len(s) == 4
    with pytest.warns(DeprecationWarning):
        alias = reach.PointSet
    assert alias is reach.PositionSet
    with pytest.warns(DeprecationWarning):
        assert points.PointSet is reach.PositionSet
    with pytest.raises(TypeError):
        reach.PositionSet("pick", np.zeros((1, 3)), {}, reach.OrientationSet.identity())  # no own orientations any more


def test_poses_with_their_own_orientation_are_gone():
    for name in ("pose", "poses"):
        with pytest.raises(AttributeError, match="removed"):
            getattr(points, name)
    with pytest.raises(TypeError):
        points.from_interests([], np.eye(4), as_pose=True)


def test_analyze_takes_a_position_set_and_an_orientation_set_and_crosses_them():
    arm = ur5e()
    o = reach.OrientationSet.sample(tilt_step_deg=90, n_rolls=4)
    belt = points.lattice("belt", reach.Box((0.5, 0.0, 0.1), (0.2, 0.2, 0.0)), 0.1)
    drop = points.point("drop", (0.3, -0.4, 0.3))
    result = reach.analyze(arm, reach.ReachConfig(steps_across=3, n_fk=1_000, joint_cells=7), positions=[belt, drop], orientations=o)
    for name in ("bubble", "belt", "drop"):
        m = result.points[name]
        assert m.n_orientations == len(o) and np.array_equal(m.orientations.R, o.R)  # EVERY orientation at EVERY position
    assert result.points["belt"].n_positions == len(belt)
    single = reach.analyze(arm, reach.ReachConfig(steps_across=3, n_fk=1_000, joint_cells=7), positions=belt, orientations=o)
    assert list(single.set_maps) == ["belt"]  # one PositionSet, not a list: the 90 % case


def test_named_poses_and_interests_become_positions_in_the_shared_set():
    class Named:
        def __init__(self, name, q):
            self.name, self.joint_names, self.positions, self.tool_pose = name, ("yaw", "shoulder", "elbow"), q, None

    arm = shoulder3()
    sets = points.from_named_poses([Named("ready", (0.1, 0.4, -0.6))], arm)
    assert len(sets) == 1 and isinstance(sets[0], reach.PositionSet) and sets[0].kind == "points"
    T, _ = arm.forward(np.array([[0.1, 0.4, -0.6]]))
    assert np.allclose(sets[0].positions[0], T[0, :3, 3])
    assert sets[0].source["tool_pose"] is not None  # its orientation is provenance, never asked on its own


# ============================================================================== 3. the config payload
def test_reach_config_round_trips_and_records_how_a_result_was_computed(tmp_path):
    cfg = reach.ReachConfig(step=(0.24, 0.3, 0.2), grid_shape="box", n_fk=1_000, joint_axes=((1, 2),), joint_cells=7,
                            orientation=reach.OrientationConfig(down=(0.0, 0.0, -1.0), tilt_step_deg=90, roll_step_deg=90, max_tilt_deg=180))
    assert reach.ReachConfig.from_json(json.loads(json.dumps(cfg.to_json()))) == cfg
    assert reach.ReachConfig(step=0.1).step == (0.1, 0.1, 0.1)  # one number is every axis
    result = reach.analyze(ur5e(), cfg)
    assert result.reach_config == cfg
    assert len(result.reach.orientations) == len(cfg.orientation.build())
    xs, ys, zs = (np.unique(np.round(result.reach.positions[:, a], 9)) for a in range(3))
    assert np.allclose(np.diff(xs), 0.24) and np.allclose(np.diff(ys), 0.3) and np.allclose(np.diff(zs), 0.2)  # per axis
    from robot_reach.compare import ReachVoxels  # the compare viewer reads the per-axis lattice too

    vox = ReachVoxels.from_result(result)
    assert np.allclose(vox.step_xyz, (0.24, 0.3, 0.2)) and vox.step == 0.2
    assert np.array_equal(vox.lookup(result.reach.positions), np.arange(result.reach.n_positions))
    loaded = reach.load(result.save(tmp_path / "r"))
    assert loaded.reach_config == cfg
    assert json.loads((tmp_path / "r" / "result.json").read_text())["schema"] == "robot_reach.result.v4"


def test_a_user_defined_position_generator_is_a_grid_shape():
    def ring(cloud_points, step):
        """Positions on a ring at z = 0.3: an arbitrary user generator."""
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        return np.stack([0.35 * np.cos(a), 0.35 * np.sin(a), np.full_like(a, 0.3)], axis=1)

    result = reach.analyze(shoulder3(), reach.ReachConfig(grid_shape=ring, n_fk=1_000, joint_cells=7,
                                                          orientation=reach.OrientationConfig(tilt_step_deg=90, roll_step_deg=180)))
    assert result.reach.n_positions == 12
    assert result.config["settings"]["grid_shape"] == "custom"
    assert result.reach_config.to_json()["grid_shape"].endswith("ring")


def test_old_keyword_arguments_still_work_with_a_deprecation_warning():
    arm = rr()
    with pytest.warns(DeprecationWarning, match="ReachConfig"):
        old = reach.analyze(arm, steps_across=6, n_fk=400, joint_cells=7)
    new = reach.analyze(arm, reach.ReachConfig(steps_across=6, n_fk=400, joint_cells=7))
    assert np.array_equal(old.reach.code, new.reach.code) and old.reach_config == new.reach_config
    with pytest.warns(DeprecationWarning, match="positions="):
        via_points = reach.analyze(arm, reach.ReachConfig(steps_across=6, n_fk=400, joint_cells=7), points=[points.point("p", (0.5, 0.0, 0.0))])
    assert "p" in via_points.set_maps
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reach.analyze(arm, reach.ReachConfig(steps_across=6, n_fk=400, joint_cells=7))  # the new call warns nothing


def test_the_split_types_come_from_robot_geometry_utils_and_the_add_ons_are_gone():
    """2026-12-06 split: PositionSet / OrientationSet are robot_geometry_utils' classes, re-exported; the add-on modules
    left (robot_placement, robot_ready_pose) and importing one names its new home, without robot_reach importing it."""
    import importlib
    import sys
    from pathlib import Path

    import pytest
    import robot_geometry_utils

    import robot_reach as reach

    assert reach.PositionSet is robot_geometry_utils.PositionSet and reach.OrientationSet is robot_geometry_utils.OrientationSet
    package = Path(reach.__file__).parent
    for name, home in (("placement", "robot_placement"), ("mounting", "robot_placement"), ("ready", "robot_ready_pose"),
                       ("rest", "robot_ready_pose"), ("goals", "robot_ready_pose"), ("pick_viewer", "robot_ready_pose"),
                       ("camera_view", "robot_ready_pose")):
        assert not (package / f"{name}.py").exists(), name
        with pytest.raises(ImportError, match=home):
            importlib.import_module(f"robot_reach.{name}")
    assert not any(m.split(".")[0] in ("robot_placement", "robot_ready_pose") for m in sys.modules if m.startswith("robot_"))
