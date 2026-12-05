"""robot_reach.placement: the optimiser recovers a placement known analytically, fixed params stay fixed,
coverage is monotone under the nested workspace kinds, and a tilted base is judged against the world's down."""

import numpy as np
import pytest

import robot_reach as rr
from robot_reach.orientations import OrientationSet
from robot_reach.placement import (
    KINDS,
    SECONDARY,
    Param,
    ReachGrid,
    WorkBox,
    covered_mask,
    evaluate,
    optimise,
    place,
    pose_matrix,
    rpy_matrices,
)
from robot_reach.robots import ur5e

R_BALL = 1.0
STEP = 0.02


def ball_grid(radius=R_BALL, step=STEP, orientations: OrientationSet | None = None, valid_orient=None) -> ReachGrid:
    """A toy arm whose reach is a solid ball of `radius` round its base: the hidden ground truth."""
    n = int(np.ceil((radius + 2 * step) / step))
    ax = np.arange(-n, n + 1) * step
    pos = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    inside = np.linalg.norm(pos, axis=1) <= radius
    if orientations is None:
        return ReachGrid("ball", pos, step, inside[:, None], np.array([[0.0, 0.0, -1.0]]), oriented=False)
    ok_o = np.ones(len(orientations), bool) if valid_orient is None else valid_orient(orientations.R[:, :, 2])
    return ReachGrid("ball", pos, step, inside[:, None] & ok_o[None], orientations.R[:, :, 2], oriented=True)


BOX = WorkBox(size=(0.6, 0.4, 0.2), center=(0.0, 0.0, 0.1))  # floor at z = 0
FREE_XYZ = {"x": Param.free(-1.5, 1.5), "y": Param.free(-1.5, 1.5), "z": Param.free(-1.5, 1.5)}


def test_recovers_the_highest_and_lowest_mount_of_a_ball_reach():
    # Hidden ground truth: a ball reach covers the whole box from (0, 0, z) exactly while the farthest corners
    # (the bottom ones, for a base above) are within R: z* = sqrt(R^2 - (W/2)^2 - (L/2)^2) over the floor.
    grid = ball_grid()
    w, l, h = BOX.size
    z_high = np.sqrt(R_BALL**2 - (w / 2) ** 2 - (l / 2) ** 2)
    z_low = h - z_high
    top = optimise(grid, BOX, params=FREE_XYZ, secondary="highest", step=0.05)
    assert top.best.coverage == 1.0
    assert top.best.pose[2] == pytest.approx(z_high, abs=1.5 * STEP)
    assert np.abs(top.best.pose[:2]).max() < 3 * STEP
    low = optimise(grid, BOX, params=FREE_XYZ, secondary="lowest", step=0.05)
    assert low.best.coverage == 1.0
    assert low.best.pose[2] == pytest.approx(z_low, abs=1.5 * STEP)
    assert np.abs(low.best.pose[:2]).max() < 3 * STEP
    # just past the optimum the box is no longer covered: the answer is the boundary, not a lucky interior point
    assert place(grid, BOX, [0, 0, z_high + 3 * STEP, 0, 0, 0]).coverage < 1.0


def test_too_big_a_box_reports_partial_coverage_and_options():
    grid = ball_grid()
    big = WorkBox(size=(2.4, 0.4, 0.2), center=(0.0, 0.0, 0.1))
    s = optimise(grid, big, params=FREE_XYZ, secondary="highest", step=0.05)
    assert 0.5 < s.best.coverage < 1.0
    assert s.options[0] is s.best and all(o.key() <= s.best.key() for o in s.options)


def test_fixed_params_stay_fixed():
    grid = ball_grid()
    params = {"x": Param.free(-1.0, 1.0), "y": Param.fixed(0.123), "z": Param.fixed(0.7), "yaw": Param.fixed(0.3)}
    s = optimise(grid, BOX, params=params, secondary="most margin", step=0.05)
    for o in s.options:
        assert o.pose[1] == 0.123 and o.pose[2] == 0.7 and o.pose[5] == 0.3
        assert o.pose[3] == 0.0 and o.pose[4] == 0.0
    assert s.free == ("x",)
    none_free = optimise(grid, BOX, params={"z": Param.fixed(0.5)}, step=0.05)
    assert none_free.evaluated == 1 and np.array_equal(none_free.best.pose, [0, 0, 0.5, 0, 0, 0])


def test_keep_out_never_puts_the_base_in_the_box():
    grid = ball_grid()
    s = optimise(grid, BOX, params=FREE_XYZ, secondary="most margin", step=0.05, keep_out=0.05)
    for o in s.options:
        assert not BOX.contains(o.pose[:3], 0.05)[0]


@pytest.fixture(scope="module")
def ur5e_result():
    return rr.analyze(ur5e(), steps_across=8, joint_axes=[])


@pytest.fixture(scope="module")
def ur5e_grid(ur5e_result):
    return ReachGrid.from_result(ur5e_result)


def test_coverage_is_monotone_under_nested_kinds(ur5e_grid):
    rng = np.random.default_rng(1)
    box = WorkBox(size=(0.5, 0.35, 0.15), center=(0.0, 0.0, 0.0))
    pts = box.points(0.05)
    poses = np.column_stack([rng.uniform(-0.6, 0.6, (200, 3)), rng.uniform(-np.pi, np.pi, (200, 3))])
    covered = np.stack([evaluate(ur5e_grid, pts, poses, kind, keep_out=-1)[0] for kind in KINDS])
    assert np.all(np.diff(covered, axis=0) <= 0)
    assert covered[0].max() > covered[-1].min()  # the kinds actually differ somewhere


def test_level_base_matches_the_saved_masks(ur5e_grid, ur5e_result):
    # roll = pitch = 0: the world's down is the base's down, so the re-picked subsets are the saved ones
    res = ur5e_result
    for kind, saved in (("reachable", "reachable"), ("top_down", "four_dof"), ("hemisphere", "hemisphere"),
                        ("dexterous", "dexterous")):
        assert np.array_equal(ur5e_grid.mask(kind), res.reach.workspace(saved))
    lv = ur5e_grid.levels()
    assert np.array_equal(lv, res.reach.levels())


def test_a_hanging_base_is_judged_against_the_worlds_down():
    # only approaches within 50 deg of the BASE's -Z work: upright, top-down covers the box; hung upside down
    # (roll 180), the world's down is the base's +Z and nothing top-down is left, while reachable still is.
    ors = OrientationSet.sample(tilt_step_deg=45.0, n_rolls=4)
    grid = ball_grid(orientations=ors, valid_orient=lambda z: z @ np.array([0, 0, -1.0]) >= np.cos(np.radians(50)))
    box = WorkBox(size=(0.4, 0.3, 0.1), center=(0.0, 0.0, -0.6))
    upright = [0, 0, 0, 0, 0, 0]
    hanging = [0, 0, -1.2, np.pi, 0, 0]
    assert place(grid, box, upright, kind="top_down").coverage == 1.0
    assert place(grid, box, hanging, kind="reachable").coverage == 1.0
    assert place(grid, box, hanging, kind="top_down").coverage == 0.0
    # a 10 deg pitch: no sampled approach within 2 deg of the world's down -> top-down and hemisphere fall back to
    # dexterous (the map has no data for that approach; this arm is never dexterous), the error is reported,
    # reachable is unaffected
    tilted = [0, 0, 0, 0, np.radians(10), 0]
    assert place(grid, box, tilted, kind="top_down").approach_error_deg == pytest.approx(10.0, abs=1e-6)
    assert place(grid, box, tilted, kind="top_down").coverage == 0.0
    assert place(grid, box, tilted, kind="hemisphere").coverage == 0.0
    assert place(grid, box, tilted, kind="reachable").coverage == 1.0
    full = ball_grid(orientations=ors)  # every orientation works everywhere: the fallback covers it all
    assert place(full, box, tilted, kind="top_down").coverage == 1.0
    # pitched by exactly one sampled ring (45 deg): a sampled approach IS world-down again
    ring = place(grid, box, [0, 0, 0, 0, np.radians(45), 0], kind="top_down")
    assert ring.approach_error_deg == pytest.approx(0.0, abs=1e-6)
    assert place(grid, box, upright, kind="top_down").approach_error_deg == pytest.approx(0.0, abs=1e-6)


def test_covered_mask_agrees_with_evaluate(ur5e_grid):
    box = WorkBox(size=(0.5, 0.35, 0.15), center=(0.3, 0.1, 0.0))
    pts = box.points(0.05)
    pose = np.array([0.0, 0.0, 0.2, 0.0, 0.3, 0.5])
    for kind in KINDS:
        n = covered_mask(ur5e_grid, pts, pose, kind).sum()
        assert n == evaluate(ur5e_grid, pts, pose[None], kind, keep_out=-1)[0][0]


def test_geometry_conventions():
    rpy = np.array([0.3, -0.2, 1.1])
    from robot_reach.viewer import rpy_matrix

    assert np.allclose(rpy_matrices(rpy), rpy_matrix(np.degrees(rpy)))
    T = pose_matrix([1, 2, 3, *rpy])
    assert np.allclose(T[:3, 3], [1, 2, 3])
    box = WorkBox(size=(0.4, 0.2, 0.1), center=(1, 0, 0), yaw=np.pi / 2)
    assert np.allclose(np.ptp(box.points(0.1), axis=0), [0.2, 0.4, 0.1])  # yawed 90: width runs along world y
    assert SECONDARY == ("highest", "lowest", "most margin")


def test_viewer_builds_and_optimises(ur5e_result):
    pytest.importorskip("viser")
    from robot_reach.placement_viewer import PlacementViewer

    viewer = PlacementViewer(ur5e_result, port=0, optimise_on_start=False)
    try:
        viewer.g_free["x"].value = True
        viewer.optimise()
        assert viewer.search is not None and viewer.search.best.coverage > 0
        viewer.g_kind.value = "dexterous"
        viewer.g_slice_axis.value = "height (z)"
        viewer.g_all_slices.value = True
        viewer.apply_option(0)
    finally:
        viewer.server.stop()


# ---------------------------------------------------------------------------------------- arm clear of the belt plane
from robot_reach.placement import ArmBody, arm_posture, body_lowest_z  # noqa: E402
from robot_reach.robots import shoulder3  # noqa: E402

H_SH, L1, L2 = 0.10, 0.30, 0.25


@pytest.fixture(scope="module")
def elbow_down():
    """A yaw + pitch + elbow arm held to ELBOW-DOWN, forward-only postures (elbow 5..150°, shoulder ±90°, yaw ±90°):
    reaching below its shoulder, the elbow dips under the line to the target, so the belt plane bites."""
    import dataclasses

    arm = shoulder3(height=H_SH, l1=L1, l2=L2, lower_deg=(-90.0, -90.0, 5.0), upper_deg=(90.0, 90.0, 150.0),
                    torque_limits=(1e6, 1e6, 1e6))
    stock_fk = arm.fk

    def fk(q):  # a tool frame that keeps the world's axes (a point tool): only the tip moves rigidly with it
        T = np.array(stock_fk(q))
        T[:, :3, :3] = np.eye(3)
        return T

    # WHY: shoulder3's own tool frame runs along the forearm, so by the generic rule the forearm IS tool there
    arm = dataclasses.replace(arm, fk=fk)
    res = rr.analyze(arm, steps_across=16, joint_axes=[])
    return res, ReachGrid.from_result(res)


def _oracle(res, grid, box_points, pose, floor):
    """Independent truth: per box point, its nearest grid point (argmin over positions) has a stored solution whose
    base, shoulder and elbow (this test's own forward geometry from q, not ArmBody) are all at or above `floor`."""
    T = pose_matrix(pose)
    local = (np.asarray(box_points) - T[:3, 3]) @ T[:3, :3]
    out = np.zeros(len(local), bool)
    for n, p in enumerate(local):
        d = np.linalg.norm(grid.positions - p, axis=1)
        k = int(np.argmin(d))
        if d[k] > grid.step * 0.87 or not grid.valid[k].any():  # outside the lattice's voxels
            continue
        for _o, _s, q in res.reach.solutions(k):
            yaw, a = q[0], q[1]
            elbow = np.array([L1 * np.cos(a) * np.cos(yaw), L1 * np.cos(a) * np.sin(yaw), H_SH + L1 * np.sin(a)])
            body = np.stack([np.zeros(3), [0, 0, H_SH], elbow]) @ T[:3, :3].T + T[:3, 3]
            if body[:, 2].min() >= floor - 1e-9:
                out[n] = True
                break
    return out


def test_tool_is_found_generically(elbow_down):
    res, grid = elbow_down
    assert grid.body.mode == "skeleton"
    assert grid.body.tool_parts == ["skeleton point 3"]  # the tip; base, shoulder, elbow are body
    ur = ReachGrid.from_result(rr.analyze(ur5e(), steps_across=6, joint_axes=[]))
    if ur.body.mode == "meshes":
        assert "wrist_3_link" in ur.body.tool_parts and "forearm_link" in ur.body.body_parts


def test_belt_plane_matches_an_independent_oracle_and_changes_the_answer(elbow_down):
    res, grid = elbow_down
    box = WorkBox(size=(0.30, 0.30, 0.10), center=(0.30, 0.0, 0.05))  # floor at z = 0
    pts = box.points(0.025)
    changed = False
    for pose in ([0.0, 0.0, 0.15, 0, 0, 0], [0.0, 0.0, 0.25, 0, 0, 0], [0.05, 0.05, 0.12, 0, 0, 0.3],
                 [0.0, 0.0, 0.20, 0, np.radians(10.0), 0]):  # on a tilt bucket: exact
        on = covered_mask(grid, pts, pose, floor_z=box.floor_z)
        off = covered_mask(grid, pts, pose)
        truth = _oracle(res, grid, pts, pose, box.floor_z)
        assert np.array_equal(on, truth), pose
        assert np.all(on <= off)
        changed |= on.sum() < off.sum()
        assert place(grid, box, pose, step=0.025).covered == on.sum()  # evaluate agrees with covered_mask
        assert place(grid, box, pose, step=0.025, clear_floor=False).covered == off.sum()
    assert changed  # the plane provably removes points the bare reach map counts
    # off a tilt bucket the cached value is lowered by radius x angle: never claims more than the truth
    pose = [0.0, 0.0, 0.20, 0, np.radians(10.2), 0]
    assert np.all(covered_mask(grid, pts, pose, floor_z=box.floor_z) <= _oracle(res, grid, pts, pose, box.floor_z))
    # a clearance keeps a gap: 40 mm drops more points
    assert covered_mask(grid, pts, [0, 0, 0.15, 0, 0, 0], floor_z=0.0, clearance=0.04).sum() < \
        covered_mask(grid, pts, [0, 0, 0.15, 0, 0, 0], floor_z=0.0).sum()


def test_optimum_and_drawn_arm_clear_the_plane(elbow_down):
    res, grid = elbow_down
    box = WorkBox(size=(0.30, 0.30, 0.10), center=(0.30, 0.0, 0.05))
    params = {"x": Param.fixed(0.0), "y": Param.fixed(0.0), "z": Param.free(0.0, 0.6)}
    on = optimise(grid, box, params=params, secondary="lowest", step=0.025)
    off = optimise(grid, box, params=params, secondary="lowest", step=0.025, clear_floor=False)
    assert on.best.floor_checked and not off.best.floor_checked
    # the truth at the optimiser's own answer
    assert on.best.covered == _oracle(res, grid, box.points(0.025), on.best.pose, box.floor_z).sum()
    assert on.best.covered < off.best.covered or on.best.pose[2] > off.best.pose[2] + 1e-9
    q, _ = arm_posture(res, grid, box, on.best.pose)
    assert body_lowest_z(grid, q, on.best.pose) >= box.floor_z - 1e-9


def test_toggle_off_reproduces_the_old_numbers(ur5e_grid):
    rng = np.random.default_rng(2)
    box = WorkBox(size=(0.5, 0.35, 0.15), center=(0.0, 0.0, 0.0))
    pts = box.points(0.05)
    poses = np.column_stack([rng.uniform(-0.6, 0.6, (100, 3)), rng.uniform(-np.pi, np.pi, (100, 3))])
    bare = ReachGrid(ur5e_grid.name, ur5e_grid.positions, ur5e_grid.step, ur5e_grid.valid, ur5e_grid.approach_axes,
                     ur5e_grid.oriented, ur5e_grid.meta)  # no body: what the module computed before the plane existed
    for kind in KINDS:
        a = evaluate(ur5e_grid, pts, poses, kind, box=box)  # floor_z None: off
        b = evaluate(bare, pts, poses, kind, box=box, floor_z=0.0)  # no body: never checked
        for x, y in zip(a, b):
            assert np.array_equal(x, y)
    s0 = optimise(bare, box, kind="top_down", step=0.05)
    s1 = optimise(ur5e_grid, box, kind="top_down", step=0.05, clear_floor=False)
    assert np.array_equal(s0.best.pose, s1.best.pose) and s0.best.covered == s1.best.covered


def test_belt_plane_keeps_coverage_monotone_over_nested_kinds(ur5e_grid):
    rng = np.random.default_rng(3)
    box = WorkBox(size=(0.5, 0.35, 0.15), center=(0.0, 0.0, 0.075))
    pts = box.points(0.05)
    poses = np.column_stack([rng.uniform(-0.5, 0.5, (60, 2)), rng.uniform(0.0, 0.6, 60),
                             np.radians(rng.choice([0.0, 45.0, 60.0], (60, 2))), rng.uniform(-np.pi, np.pi, 60)])
    on = np.stack([evaluate(ur5e_grid, pts, poses, kind, keep_out=-1, floor_z=box.floor_z)[0] for kind in KINDS])
    off = np.stack([evaluate(ur5e_grid, pts, poses, kind, keep_out=-1)[0] for kind in KINDS])
    assert np.all(np.diff(on, axis=0) <= 0)
    assert np.all(on <= off) and on.sum() < off.sum()
