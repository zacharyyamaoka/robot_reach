"""robot_reach.compare: N finished analyses in one world, one level for all (lock step).

Ground truths are hidden toy reaches (a solid ball, a shell) whose answers are known analytically, plus one real
closed-form UR5e analysis for the end-to-end path (save -> compare -> atlas)."""

import numpy as np
import pytest

import robot_reach as rr
from robot_reach.compare import (
    LEVELS,
    Comparison,
    ReachVoxels,
    compare,
    covered_mask,
    mesh_volume,
    outline_segments,
    voxel_surface,
)
from robot_reach.orientations import OrientationSet
from robot_reach.sampling import Box

STEP = 0.05


def lattice(radius: float, step: float = STEP, phase: float = 0.0) -> np.ndarray:
    n = int(np.ceil((radius + 2 * step) / step))
    ax = np.arange(-n, n + 1) * step + phase
    return np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)


def ball(name="ball", radius=0.5, step=STEP, phase=0.0, inner=0.0, orientations=None, ok_orient=None) -> ReachVoxels:
    """Reach = the shell inner <= |p| <= radius round the base; every orientation unless `ok_orient(approach)` says no."""
    pos = lattice(radius, step, phase)
    r = np.linalg.norm(pos, axis=1)
    inside = (r <= radius) & (r >= inner)
    if orientations is None:
        orientations = OrientationSet.sample()
    approach = orientations.R[:, :, 2]
    ok = np.ones(len(approach), bool) if ok_orient is None else ok_orient(approach)
    return ReachVoxels(name, pos, step, inside[:, None] & ok[None], approach, True)


def two_balls(**kw) -> Comparison:
    return Comparison({"small": ball("small", 0.3), "big": ball("big", 0.6, **kw)}, {})


# ------------------------------------------------------------------ surfaces
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_voxel_surface_encloses_exactly_the_voxels_holes_included(seed):
    rng = np.random.default_rng(seed)
    occ = rng.random((9, 8, 7)) < 0.45
    occ[4, 4, 3] = False  # at least one interior hole candidate
    v, f = voxel_surface(occ, origin=(0.1, -0.2, 0.3), step=0.04)
    assert mesh_volume(v, f) == pytest.approx(occ.sum() * 0.04**3, rel=1e-9)  # exact, and outward-wound (positive)


def test_shell_volume_matches_voxel_count_and_smoothing_barely_shrinks():
    cmp = Comparison({"shell": ball("shell", 0.5, inner=0.2)}, {})
    v, f = cmp.shell("shell")
    vox = cmp.volumes()["shell"]
    assert mesh_volume(v, f) == pytest.approx(vox, rel=1e-9)
    vs, fs = cmp.shell("shell", smooth=3)
    assert mesh_volume(vs, fs) == pytest.approx(vox, rel=0.03)
    # and the voxels themselves are an honest picture of the true shell (4/3 pi (R^3 - r^3)) at this step
    assert vox == pytest.approx(4 / 3 * np.pi * (0.5**3 - 0.2**3), rel=0.08)
    # never a hull: the hole round the base is not claimed
    centre = np.zeros((1, 3))
    assert not covered_mask(cmp.robots["shell"], centre, np.zeros(6), "reachable")[0]


def test_outline_segments_trace_the_pixel_boundary_with_holes():
    img = np.zeros((5, 5), bool)
    img[1:4, 1:4] = True
    img[2, 2] = False  # a hole
    seg = outline_segments(img)
    assert len(seg) == 12 + 4  # outer perimeter of a 3x3 block + the hole's
    assert np.allclose(np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1), 1.0)
    assert seg[..., 0].min() == pytest.approx(0.5) and seg[..., 0].max() == pytest.approx(3.5)


# ------------------------------------------------------------------ the judgement
def test_covered_mask_follows_the_base_pose():
    big = ball("big", 0.6)
    pts = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert covered_mask(big, pts, np.zeros(6)).tolist() == [False, True, False]
    assert covered_mask(big, pts, (1.0, 0, 0, 0, 0, 0)).tolist() == [True, False, False]
    assert covered_mask(big, pts, (1.8, 0, 0, 0, 0, np.pi / 2)).tolist() == [False, False, True]


def test_matches_the_placement_views_covered_mask():
    placement = pytest.importorskip("robot_reach.placement")  # the copied function must agree with its source
    rv = ball("b", 0.5, ok_orient=lambda a: a[:, 2] < 0.3)  # only approaches pointing down-ish work
    grid = placement.ReachGrid("b", rv.positions, rv.step, rv.valid, rv.approach_axes, True)
    pts = Box(center=(0.2, 0.1, 0.0), size=(0.8, 0.6, 0.5)).grid(0.04)
    for pose in (np.zeros(6), (0.1, -0.2, 0.05, 0.0, 0.0, 0.7), (0.0, 0.0, 0.3, np.pi, 0.0, 0.0)):
        for lv in LEVELS:
            assert np.array_equal(covered_mask(rv, pts, pose, lv), placement.covered_mask(grid, pts, pose, lv)), (pose, lv)


def test_levels_are_nested_and_judged_against_the_worlds_down():
    # reach only with the tool pointing down-ish (approach z < 0): an upside-down base flips what "down" is
    rv = ball("b", 0.4, ok_orient=lambda a: a[:, 2] < -0.5)
    cmp = Comparison({"b": rv}, {})
    masks = [cmp.mask("b", lv) for lv in LEVELS]
    for outer, inner in zip(masks, masks[1:]):
        assert not (inner & ~outer).any()  # nested
    assert masks[1].any() and not masks[3].any()  # top-down holds, dexterous (every orientation) does not
    cmp.set_pose("b", (0, 0, 0, np.pi, 0, 0))  # hung upside down: the world's down is the base's +Z
    assert not cmp.mask("b", "top_down").any()


def test_lock_step_one_level_for_every_robot():
    cmp = two_balls()
    assert cmp.level == "reachable"
    for lv in LEVELS:
        cmp.set_level(lv)
        assert all(np.array_equal(cmp.mask(n), cmp.robots[n].mask(lv, cmp.approach_base(n))) for n in cmp.names)
        assert set(cmp.volumes()) == set(cmp.names)
    with pytest.raises(ValueError):
        cmp.set_level("four_dof")  # not a compare level: the lock-step state never takes an unknown one
    assert cmp.level == "dexterous"


# ------------------------------------------------------------------ N robots
def test_box_coverage_is_robots_by_levels_and_counts_points():
    cmp = two_balls()
    box = Box(center=(0.45, 0.0, 0.0), size=(0.2, 0.2, 0.2))  # outside the small ball, inside the big one
    cov = cmp.box_coverage(box, step=0.05)
    assert cov.fraction.shape == (2, len(LEVELS))
    assert cov["big"]["reachable"] == 1.0 and cov["small"]["reachable"] == 0.0
    cmp.set_pose("small", (0.45, 0, 0, 0, 0, 0))  # move the small robot onto the box: it covers it now
    assert cmp.box_coverage(box, step=0.05)["small"]["reachable"] == 1.0
    pts = box.grid(0.05)
    assert cov.n_points == len(pts)


def test_edge_error_zero_on_a_shared_grid_and_stated_otherwise():
    cmp = two_balls()
    assert max(cmp.edge_error().values()) == pytest.approx(0.0, abs=1e-9)
    mixed = Comparison({"fine": ball("fine", 0.5, step=0.05), "coarse": ball("coarse", 0.5, step=0.08, phase=0.013)}, {})
    err = mixed.edge_error()
    assert err["fine"] == pytest.approx(0.0, abs=1e-9)
    assert 0.0 < err["coarse"] <= 0.08 / 2 + 1e-9
    moved = two_balls()
    moved.set_pose("big", (0.02, 0, 0, 0, 0, 0))  # off the shared lattice's phase by 20 mm
    assert moved.edge_error()["big"] == pytest.approx(0.02, abs=1e-9)


def test_section_outlines_lie_on_the_plane():
    cmp = two_balls()
    sec = cmp.section("y", 0.0)
    for n in cmp.names:
        seg = sec["outlines"][n]
        assert len(seg) and np.allclose(seg[..., 1], 0.0)
    # the big ball's outline reaches out to about its radius along x
    assert np.abs(sec["outlines"]["big"][..., 0]).max() == pytest.approx(0.6, abs=1.5 * STEP)


# ------------------------------------------------------------------ end to end on real (saved) analyses
@pytest.fixture(scope="module")
def saved_ur(tmp_path_factory):
    from robot_reach.robots import ur5e

    folder = tmp_path_factory.mktemp("cmp")
    out = {}
    for name, scale in (("small", 0.6), ("ur5e", 1.0)):
        arm = ur5e(dh={"d1": 0.1625 * scale, "a2": -0.425 * scale, "a3": -0.3922 * scale, "d4": 0.1333 * scale,
                       "d5": 0.0997 * scale, "d6": 0.0996 * scale})
        # coarse on purpose (seconds): 150 mm voxels, 6 approaches x 4 rolls, a small FK cloud
        res = rr.analyze(arm, step=0.15, orientations=OrientationSet.sample(tilt_step_deg=90.0, n_rolls=4), n_fk=2000,
                         joint_axes=[(1, 2)], joint_cells=9)
        out[name] = res.save(folder / name)
    return out


def test_compare_reads_saved_results_and_never_analyses(saved_ur, monkeypatch):
    import sys

    def no_analysis(*_a, **_k):
        raise AssertionError("compare must never analyse")

    monkeypatch.setattr(sys.modules["robot_reach.analyze"], "analyze", no_analysis)
    monkeypatch.setattr(rr, "analyze", no_analysis)
    cmp = rr.compare([saved_ur["small"], saved_ur["ur5e"]])
    assert cmp.names == ("small", "ur5e")
    vol = cmp.volumes("reachable")
    assert vol["ur5e"] > vol["small"] > 0
    for lv in LEVELS:
        v, f = cmp.shell("ur5e", lv)
        assert mesh_volume(v, f) == pytest.approx(cmp.volumes(lv)["ur5e"], rel=1e-9)


def test_outline_atlas_draws_one_column_per_level(saved_ur):
    pytest.importorskip("matplotlib")
    from robot_reach.plots import outline_atlas

    fig = outline_atlas([saved_ur["small"], saved_ur["ur5e"]])
    assert len(fig.axes) == 3 * len(LEVELS)
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_viewer_switches_every_robot_in_lock_step(saved_ur):
    pytest.importorskip("viser")
    cmp = compare([saved_ur["small"], saved_ur["ur5e"]])
    from robot_reach.compare_viewer import CompareViewer

    v = CompareViewer(cmp, port=0)
    try:
        v.set_level("hemisphere")
        assert cmp.level == "hemisphere" and v.g_level.value == "hemisphere"
        assert v.coverage is not None and v.coverage.fraction.shape == (2, len(LEVELS))
        v.set_pose("small", (0.3, 0.0, 0.0, 0.0, 0.0, 0.0))
        assert tuple(v.controls["small"].position) == pytest.approx((0.3, 0.0, 0.0))
        assert v.g_xyz["small"].value == pytest.approx((300.0, 0.0, 0.0))
    finally:
        v.close()
