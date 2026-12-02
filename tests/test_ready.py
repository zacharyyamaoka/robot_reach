"""robot_reach.ready: the weighted-sum ready / rest pose on the UR5e + 2F-85 belt example."""

import math

import numpy as np
import pytest

from robot_reach import ready as R

examples = pytest.importorskip("robot_reach.examples")


@pytest.fixture(scope="module")
def cell():
    try:
        arm, zone, camera = examples.ready_example()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    Q, src = R.candidates(arm, zone, joint_samples=600, hand_step=0.10)
    return arm, R.measure(arm, zone, camera, Q, src)


def test_urdf_inertials_give_gravity_torque(cell):
    arm, _ = cell
    # arm stretched horizontally: the shoulder holds every link's weight times its lever (~60 N·m for 22 kg);
    # straight up: nothing. Oracle: the URDF's masses and the arm's reach, m·g·r bounds.
    flat = R.gravity_torque(arm, np.zeros((1, 6)))[0]
    up = R.gravity_torque(arm, np.array([[0, -math.pi / 2, 0, -math.pi / 2, 0, 0]]))[0]
    assert 22 < sum(arm.masses) < 23
    assert 40 < abs(flat[1]) < 22 * 9.81 * 0.5
    assert np.all(np.abs(up) < 1e-6 + 0.5)


def test_self_collision_catches_a_folded_elbow(cell):
    arm, _ = cell
    home = np.array([[0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0]])
    folded = np.array([[0, -math.pi / 2, math.radians(175), -math.pi / 2, -math.pi / 2, 0]])
    assert not R.self_collision(arm, home)[0]
    assert R.self_collision(arm, folded)[0]


def test_ready_waits_over_the_belt_tool_down_and_clear(cell):
    _, table = cell
    s = R.score(table, R.READY)
    p = R.pick(table, s)
    local = table.zone.local(p.tcp[:3, 3])
    assert abs(local[0]) < table.zone.length / 2 and abs(local[1]) < table.zone.width / 2  # over the belt
    assert p.values["aim"]["value"] < 10  # tool down
    assert p.values["clearance"]["value"] >= 0  # clears the tallest item


def test_rest_holds_less_than_ready(cell):
    _, table = cell
    ready = R.pick(table, R.score(table, R.READY))
    rest = R.pick(table, R.score(table, R.REST))
    assert rest.values["energy"]["value"] < 0.5 * ready.values["energy"]["value"]


def test_taller_items_raise_the_pose_without_resampling(cell):
    _, table = cell
    low = R.score(table, R.READY, item_height=0.02)
    high = R.score(table, R.READY, item_height=0.20)
    assert len(high.order) < len(low.order)  # more poses would hit the items
    assert table.hand[high.best][2] > table.hand[low.best][2]
    gap = table.low_over[high.order] - 0.20
    assert np.all(gap >= 0)


def test_a_weight_moves_the_pick(cell):
    _, table = cell
    only_camera = R.score(table, {"occlusion": 1.0})
    assert only_camera.raw["occlusion"][only_camera.best] == pytest.approx(np.nanmin(np.where(only_camera.passed, only_camera.raw["occlusion"], np.nan)))
    only_ready = R.score(table, {"readiness": 1.0})
    assert only_ready.raw["readiness"][only_ready.best] == pytest.approx(np.nanmin(np.where(only_ready.passed, only_ready.raw["readiness"], np.nan)))
    with pytest.raises(ValueError):
        R.score(table, {"speed": 1.0})


def test_table_round_trip(cell, tmp_path):
    _, table = cell
    back = R.PoseTable.load(table.save(tmp_path / "t.ready.npz"))
    a, b = R.score(table, R.READY), R.score(back, R.READY)
    assert a.best == b.best and a.total[a.best] == pytest.approx(b.total[b.best])


def test_a_tilted_belt_measures_clearance_along_its_normal():
    tilt = math.radians(5.0)
    zone = R.PickZone(centre=(0.5, 0.0, 0.0), length=0.4, width=0.4, normal=(-math.sin(tilt), 0.0, math.cos(tilt)))
    a, c = zone.axes
    assert abs(a @ zone.up) < 1e-12 and abs(c @ zone.up) < 1e-12
    edge = zone.points(0.0, grid=2)
    assert np.allclose(zone.local(edge)[:, 2], 0.0)  # every corner sits on the surface
    assert zone.floor_z == pytest.approx(edge[:, 2].min()) and zone.floor_z < 0.0  # the low edge, not the centre
    p = np.asarray(zone.centre) + 0.1 * zone.up
    assert zone.local(p)[2] == pytest.approx(0.1)


def test_anchors_fix_the_scale(cell):
    _, table = cell
    free = R.score(table, R.REST)
    anchored = R.score(table, R.REST, anchors={"energy": (0.0, 5.0)})
    i = free.best
    lo, hi = free.norm["energy"]
    assert free.cost["energy"][i] == pytest.approx((free.raw["energy"][i] - lo) / (hi - lo))
    assert anchored.cost["energy"][i] == pytest.approx(min(1.0, anchored.raw["energy"][i] / 5.0))
    with pytest.raises(ValueError):
        R.score(table, R.REST, anchors={"clearance": (0.0, 1.0)})


def test_merge_appends_rows(cell):
    _, table = cell
    both = table.merge(table, note="twice")
    assert len(both) == 2 * len(table) and both.notes[-1] == "twice"
    s = R.score(both, R.READY)
    assert s.total[s.best] == pytest.approx(R.score(table, R.READY).total[R.score(table, R.READY).best])
