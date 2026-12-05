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
