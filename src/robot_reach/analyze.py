"""analyze(): compute everything once; ReachResult: the result log you view later.

WHY compute-once, view-later (Zach, 2026-11-19: "it does the computation once and then you can like
view the results in viser. Reachmap.display()"; kept from v1, "Reach computation remains independent
of visualization"): the result is plain arrays on disk, so a viewer, a report, a notebook or
another package reads the same numbers, and nothing recomputes to look.

The contract (2026-12-06, lane A): `analyze(arm, config)` takes ONE `ReachConfig` (how to compute: voxel step per
axis, grid shape or your generator, FK samples, joint maps, orientation recipe), and optionally explicit inputs:
`positions=` (a `PositionSet`, or several named ones) and `orientations=` (ONE `OrientationSet`). Every orientation
is asked at every position of every set; "bubble" (`result.reach`) is the arm's own fitted grid, the other sets are
`result.points[name]`, saved as `sets/<name>.reach.npz`. The config is recorded in result.json ("reach_config") and
read back by `load` as `result.reach_config`. The old keyword arguments (`step=`, `n_fk=`, ..., `points=`) still work
for one release, with a DeprecationWarning.

Saved results stay readable forever: result.v1-v3 load through `_upgrade_result` (a v1-v3 config becomes a
`ReachConfig` by `ReachConfig.from_legacy`; a v3 "pose" set keeps its own saved orientation, read-only), and the
committed files in tests/fixtures/saved/ (written by the previous code) are loaded by tests/test_saved_formats.py.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import json
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import schema as _schema
from .arm import Arm
from .codes import LEVEL_NAMES, Code
from .config import OrientationConfig, ReachConfig
from .joint_space import JointMap, JointRanges, joint_map, joint_ranges
from .orientations import OrientationSet
from .reach import ReachMap, reach_map
from .points import BUBBLE, PositionSet, flatten, grid_for_cloud
from .sampling import Box, fk_cloud, sample_joints

RESULT_VERSION = 4
RESULT_SCHEMA = _schema.name("result", RESULT_VERSION)
# v2 (2026-11-23): a sweep also saves `uniform` (every posture had the cell's code), the ranges the
# other joints were sampled over and the samples per cell. v1 still loads; those fields read as unknown.
# v3 (2026-11-23, round 2): config["settings"] records everything the reach map was computed with (grid
# step, grid shape, lattice, orientation steps), the grid is kept inside the tightest shape, joint-range
# histograms use 10° bins, and the reach map tags IK configurations. v1/v2 still load (`settings_of`).
# v4 (2026-12-06, the core contract): config["reach_config"] is the `ReachConfig` the result was computed with,
# settings["step_xyz_m"] the per-axis voxel step, and every named set is a position set asked the ONE orientation set
# (no "pose" sets). v1-v3 load through `_upgrade_result`.
READABLE_SCHEMAS = tuple(_schema.name("result", v) for v in range(1, RESULT_VERSION + 1))
GRID_SHAPES = ("box", "sphere", "cylinder", "hull")
_UNSET = object()  # a deprecated keyword the caller did not pass


@dataclass(eq=False)
class ReachResult:
    arm_info: dict
    cloud_q: np.ndarray  # (N, dof) joint samples
    cloud_p: np.ndarray  # (N, 3) their FK positions (NaN where FK failed)
    cloud_code: np.ndarray  # (N,) joint-space code of each sample
    reach: ReachMap | None
    joint_maps: list[JointMap]
    ranges: JointRanges
    config: dict
    timings: dict
    arm: Arm | None = None  # live functions; None when loaded and the arm cannot be rebuilt
    path: Path | None = field(default=None)
    point_sets: dict[str, PositionSet] = field(default_factory=dict)  # every named set but the bubble, in order
    set_maps: dict[str, ReachMap] = field(default_factory=dict)  # each one's ReachMap, same keys
    reach_config: ReachConfig | None = None  # how it was computed (read back from result.json; upgraded for v1-v3)

    # ------------------------------------------------------------------ named point sets
    @property
    def points(self) -> dict[str, ReachMap]:
        """Every named set's `ReachMap`: "bubble" (= `reach`, when there is one) first, then the others in order."""
        out = {} if self.reach is None else {BUBBLE: self.reach}
        out.update(self.set_maps)
        return out

    def point_set(self, name: str) -> PositionSet:
        """The named set itself (positions, `source`); "bubble" is rebuilt from the grid."""
        if name == BUBBLE and self.reach is not None:
            settings = self.config.get("settings") or {}
            return PositionSet(BUBBLE, self.reach.positions,
                               {"generator": "bubble", "step_m": settings.get("step_xyz_m") or self.config.get("step")})
        if name not in self.point_sets:
            raise KeyError(f"no point set {name!r}; this result has {list(self.points)}")
        return self.point_sets[name]

    def with_points(self, *sets) -> ReachResult:
        """A NEW result with these sets analysed too (same arm, same orientation set, same re-checks); this one is
        untouched. A set whose name already exists is replaced. Needs the live arm.

            more = result.with_points(points.lattice("belt_fine", belt, step=0.010))"""
        if self.arm is None:
            raise ValueError("with_points needs the live arm: this result was loaded without a rebuildable one")
        new = flatten(list(sets))
        if any(s.name == BUBBLE for s in new):
            raise ValueError("'bubble' is this result's own grid: recompute it with reach.analyze(arm, reach.ReachConfig(step=...))")
        shared = None if self.reach is None or self.reach.task == "position" else self.reach.orientations
        if shared is None and self.arm.task != "position":
            shared = (self.reach_config or ReachConfig()).orientation.build()
        t = time.perf_counter()
        maps = _solve_sets(self.arm, new, shared, floor_z=self.config.get("floor_z"), singular_tol=self.config.get("singular_tol") or 0.0,
                           w_ref=self.config.get("w_ref"))
        point_sets = {**self.point_sets, **{s.name: s for s in new}}
        set_maps = {**self.set_maps, **maps}
        timings = {**self.timings, "point_sets": self.timings.get("point_sets", 0.0) + time.perf_counter() - t}
        return dataclasses.replace(self, point_sets=point_sets, set_maps=set_maps, timings=timings, path=None)

    def add_points(self, *sets) -> ReachResult:
        """`with_points` under Zach's word (2026-12-06 note: "add_points(name, points...)"). It too returns a NEW
        result; this one is untouched."""
        return self.with_points(*sets)

    def set_summary(self, name: str) -> dict:
        """One set's headline numbers: size, targets, seconds and, for a set asked over an orientation SET, the share
        of points at each level ("not tested" where the set holds none of that level's orientations); for a pose,
        reachable or not, its IK solutions, their configurations and the codes."""
        m = self.points[name]
        ps = self.point_set(name)
        out = {"kind": ps.kind, "points": m.n_positions, "orientations": m.n_orientations, "targets": m.n_positions * m.n_orientations,
               "ok_solutions": int(len(m.sol_index)), "seconds": round(float(m.seconds), 3)}
        if ps.step:
            out["step_m"] = ps.step
        if ps.kind == "pose":
            n = int(m.n_solutions.max()) if m.n_positions else 0
            out["reachable"] = n > 0
            out["ik_solutions"] = n
            out["codes"] = m.code_counts()
            if m.sol_config is not None and m.configurations is not None and len(m.sol_config):
                out["configurations"] = [m.configurations.name(int(c)) for c in m.sol_config]
        else:
            levels = m.levels()
            untested = m.untested_levels()
            keys = (3,) if m.task == "position" else (3, 4, 5, 6)
            out["share_at_least"] = {LEVEL_NAMES[k]: ("not tested" if k in untested else round(float(np.mean(levels >= k)), 4)) for k in keys}
        return out

    # ------------------------------------------------------------------ summary
    def summary(self) -> dict:
        out = {
            "arm": self.arm_info["name"],
            "dof": len(self.arm_info["joint_names"]),
            "task": self.arm_info["task"],
            "fk_samples": int(len(self.cloud_q)),
            "fk_sample_codes": _counts(self.cloud_code),
            "timings_s": {k: round(v, 3) for k, v in self.timings.items()},
        }
        if self.reach is not None:
            lv = self.reach.levels()
            out["reach"] = {
                "positions": self.reach.n_positions,
                "orientations": self.reach.n_orientations,
                "ik_branches": self.reach.n_branches,
                "targets": self.reach.n_positions * self.reach.n_orientations,
                "ok_solutions": int(len(self.reach.sol_index)),
                "branch_codes": self.reach.code_counts(),
                "points_by_level": {str(k): ("not tested" if k in self.reach.untested_levels() else int((lv == k).sum())) for k in (3, 4, 5, 6)},
                "max_solutions_at_one_pose": int(self.reach.n_solutions.max()) if self.reach.n_positions else 0,
            }
        if self.set_maps:
            out["point_sets"] = {name: self.set_summary(name) for name in self.set_maps}
        out["joint_maps"] = [
            {"axes": list(m.names), "mode": m.mode, "ok_fraction": round(float(m.ok_fraction.mean()), 4), "codes": m.code_counts()}
            for m in self.joint_maps
        ]
        return out

    # ------------------------------------------------------------------ persistence
    def save(self, folder: str | Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if self.reach is not None:
            self.reach.save(folder / "reach")
        np.savez_compressed(folder / "cloud.npz", q=self.cloud_q.astype(np.float32), p=self.cloud_p.astype(np.float32), code=self.cloud_code)
        jm = {}
        for i, m in enumerate(self.joint_maps):
            jm[f"m{i}_code"] = m.code
            jm[f"m{i}_ok"] = m.ok_fraction
            jm[f"m{i}_q0"] = m.q0
            for a, g in enumerate(m.grids):
                jm[f"m{i}_grid{a}"] = g
            if m.torque is not None:
                jm[f"m{i}_torque"] = m.torque
            if m.manipulability is not None:
                jm[f"m{i}_manip"] = m.manipulability
            if m.uniform is not None:
                jm[f"m{i}_uniform"] = m.uniform
            if m.other_ranges is not None:
                jm[f"m{i}_ranges"] = m.other_ranges
        r = self.ranges
        jm["ranges_limits"] = r.limits
        if r.used is not None:
            jm["ranges_used"], jm["ranges_edges"], jm["ranges_hist"] = r.used, r.hist_edges, r.hist
        np.savez_compressed(folder / "joint_maps.npz", **jm)
        index = []
        for name, m in self.set_maps.items():
            ps = self.point_sets[name]
            m.save(folder / "sets" / name)
            index.append({"name": name, "file": f"sets/{name}.reach.npz", "kind": ps.kind, "source": ps.source,
                          "shared_orientations": ps.kind != "pose",
                          "orientation": None if m.task == "position" else m.orientations.resolution()})
        _drop_stale_sets(folder, {entry["file"] for entry in index})
        config = dict(self.config)
        if self.reach_config is not None:
            config["reach_config"] = self.reach_config.to_json()
        doc = {
            "schema": RESULT_SCHEMA,
            "arm": self.arm_info,
            "config": config,
            "point_sets": index,
            "joint_maps": [{"axes": list(m.axes), "names": list(m.names), "mode": m.mode, "n_sweep": m.n_sweep} for m in self.joint_maps],
            "summary": self.summary(),
        }
        (folder / "result.json").write_text(json.dumps(doc, indent=2, default=_json_default))
        self.path = folder
        return folder

    def workspace(self, name: str = BUBBLE, *, frame: str = "base_link", base_xyz=(0.0, 0.0, 0.0)):
        """The downstream API: a `ReachableWorkspace` whose named regions sample checked poses, for the bubble or any
        named point set (its voxel = the set's own step).

            ws = result.workspace()
            ws.hemisphere.inside(belt).only(elbow="up").sample_pairs(100, rng)
            result.workspace("belt").top_down.sample(3, rng)
        """
        from .workspace import ReachableWorkspace

        if name == BUBBLE:
            settings = (self.config or {}).get("settings") or {}
            step = settings.get("step_xyz_m") or ((self.config or {}).get("step"))
            return ReachableWorkspace.from_reach_map(self.reach, voxel_size=step, frame=frame, base_xyz=base_xyz)
        if name not in self.set_maps:
            raise KeyError(f"no point set {name!r}; this result has {list(self.points)}")
        return ReachableWorkspace.from_reach_map(self.set_maps[name], voxel_size=self.point_sets[name].step_xyz, frame=frame, base_xyz=base_xyz)

    def display(self, **kwargs):
        """Open the viser viewer on this result (blocks until Ctrl-C unless block=False)."""
        from .viewer import ReachViewer

        return ReachViewer(self, **kwargs).run()


def load(folder: str | Path, rebuild_arm: bool = True) -> ReachResult:
    """A saved result folder, any version from result.v1 on (`_upgrade_result` brings older ones to today's layout)."""
    folder = Path(folder)
    doc = json.loads((folder / "result.json").read_text())
    version = _schema.version_of(doc.get("schema"), "result", current=RESULT_VERSION, where=str(folder))
    doc = _upgrade_result(doc, version)
    reach_path = folder / "reach.reach.npz"
    reach = ReachMap.load(reach_path) if reach_path.exists() else None
    with np.load(folder / "cloud.npz", allow_pickle=False) as z:
        cloud_q, cloud_p, cloud_code = z["q"].astype(float), z["p"].astype(float), z["code"]
    maps = []
    with np.load(folder / "joint_maps.npz", allow_pickle=False) as z:
        for i, spec in enumerate(doc["joint_maps"]):
            grids = tuple(z[f"m{i}_grid{a}"] for a in range(len(spec["axes"])))
            maps.append(
                JointMap(
                    arm_name=doc["arm"]["name"],
                    axes=tuple(spec["axes"]),
                    names=tuple(spec["names"]),
                    grids=grids,
                    code=z[f"m{i}_code"],
                    ok_fraction=z[f"m{i}_ok"],
                    mode=spec["mode"],
                    q0=z[f"m{i}_q0"],
                    torque=z[f"m{i}_torque"] if f"m{i}_torque" in z else None,
                    manipulability=z[f"m{i}_manip"] if f"m{i}_manip" in z else None,
                    uniform=z[f"m{i}_uniform"] if f"m{i}_uniform" in z else None,
                    n_sweep=int(spec.get("n_sweep", 0)),
                    other_ranges=z[f"m{i}_ranges"] if f"m{i}_ranges" in z else None,
                )
            )
        ranges = JointRanges(
            tuple(doc["arm"]["joint_names"]),
            z["ranges_limits"],
            z["ranges_used"] if "ranges_used" in z else None,
            z["ranges_edges"] if "ranges_edges" in z else None,
            z["ranges_hist"] if "ranges_hist" in z else None,
        )
    arm = rebuild(doc["arm"]) if rebuild_arm else None
    configs = getattr(arm, "configurations", None)

    def tagged(m: ReachMap) -> ReachMap:
        if m.sol_config is None and configs is not None and configs.tag is not None:
            # a map saved before IK configurations: tag its solutions now, from their postures
            return dataclasses.replace(m, sol_config=configs.configuration(m.sol_q.astype(float)), configurations=configs)
        return m

    reach = None if reach is None else tagged(reach)
    point_sets, set_maps = {}, {}
    for entry in doc.get("point_sets", []):  # absent in a folder saved before point sets: the bubble alone
        m = tagged(ReachMap.load(folder / entry["file"]))
        name = entry["name"]
        point_sets[name] = PositionSet(name, m.positions, dict(entry.get("source", {})))  # a v3 pose: kind "pose", legacy
        set_maps[name] = m
    return ReachResult(
        arm_info=doc["arm"],
        cloud_q=cloud_q,
        cloud_p=cloud_p,
        cloud_code=cloud_code,
        reach=reach,
        joint_maps=maps,
        ranges=ranges,
        config=doc["config"],
        timings=doc["summary"].get("timings_s", {}),
        arm=arm,
        path=folder,
        point_sets=point_sets,
        set_maps=set_maps,
        reach_config=ReachConfig.from_json(doc["config"]["reach_config"]),
    )


def _upgrade_result(doc: dict, version: int) -> dict:
    """result.json of any version as today's (v4) layout, oldest step first. Explicit, never guessed:

    - v1 -> v2: joint-map sweeps lack `uniform` / ranges (read as unknown by `load`, nothing to rewrite);
    - v2 -> v3: no config["settings"] (`settings_of` rebuilds them from the step and the orientation set);
    - v3 -> v4: no config["reach_config"]: rebuilt by `ReachConfig.from_legacy` from the v3 config and settings; a v3
      "pose" set keeps its own saved orientation in its reach map and reads as `kind == "pose"` (legacy, read-only)."""
    doc = dict(doc)
    config = dict(doc.get("config") or {})
    if version < 4 or "reach_config" not in config:
        config["reach_config"] = ReachConfig.from_legacy(config, doc.get("joint_maps")).to_json()
        config.setdefault("upgraded_from", _schema.name("result", version))
    doc["config"] = config
    doc.setdefault("point_sets", [])
    return doc


def rebuild(arm_info: dict) -> Arm | None:
    """Re-create an arm from its recorded factory, so an offline view can still pose it."""
    factory = arm_info.get("factory")
    if not factory:
        return None
    module, name, kwargs = factory
    try:
        return getattr(_import_factory_module(module), name)(**kwargs)
    except Exception:  # a renamed factory must not stop the data from being viewed
        return None


def _import_factory_module(module: str):
    """A dotted module, or an absolute ``/path/file.py``. WHY a file path (2026-12-05, bam_fb_v2): an arm's adapter lives with the arm
    (bam_ws), outside every package robot_reach's own venv can import, yet `view` must still rebuild it with its meshes."""
    if not module.endswith(".py"):
        return importlib.import_module(module)
    path = Path(module)
    key = f"robot_reach_factory_{abs(hash(str(path.resolve())))}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(key, None)  # a missing or broken file is retried next time, never cached half-loaded
        raise
    return mod


def analyze(
    arm: Arm,
    config: ReachConfig | None = None,
    *,
    positions=None,
    orientations: OrientationSet | None = None,
    progress=None,
    points=None,
    step=_UNSET,
    box=_UNSET,
    n_fk=_UNSET,
    joint_axes=_UNSET,
    floor_z=_UNSET,
    singular_tol=_UNSET,
    seed=_UNSET,
    grid_shape=_UNSET,
    steps_across=_UNSET,
    joint_cells=_UNSET,
) -> ReachResult:
    """Everything worth seeing about one arm, computed once.

        reach.analyze(arm)                                            # the defaults: ReachConfig()
        reach.analyze(arm, reach.ReachConfig(step=(0.05, 0.05, 0.02), orientation=reach.OrientationConfig(tilt_step_deg=30)))
        reach.analyze(arm, positions=points.lattice("belt", belt, 0.025), orientations=my_set)   # explicit inputs

    `config` says how (a `ReachConfig`; None = the defaults). `positions` is a `PositionSet` or a list of named ones,
    `orientations` the ONE `OrientationSet` asked at every position of every set (None = `config.orientation.build()`).

    1. FK cloud: joint samples -> positions, each classified (OK / torque / your FK's codes / singular).
    2. Reach map (if the arm has IK and its workspace is not a curve): every IK solution on the "bubble", the grid the
       FK cloud bounds (`config.grid_shape`: "auto" keeps the lattice inside the tightest of box, sphere, cylinder
       and convex hull, padded one step; or name one, or pass a generator), crossed with the orientation set.
       `config.floor_z` is an optional floor plane for toy arms; a real arm's collisions come from its FK/IK codes.
    3. Joint maps: the 2R picture for chosen joint pairs (slice and sweep, `config.joint_cells` per axis), or a line
       for 1 DOF.
    4. Joint ranges: limits vs the range the OK solutions actually use.
    5. Named position sets (`positions=`): each asked by the same engine with the same orientation set as the bubble,
       one `ReachMap` each in `result.points[name]`. A set named "bubble" (`points.bubble(arm, ...)`) IS step 2's grid.

    The old keyword arguments (`step=`, `box=`, `n_fk=`, `joint_axes=`, `floor_z=`, `singular_tol=`, `seed=`,
    `grid_shape=`, `steps_across=`, `joint_cells=`, and `points=` for `positions=`) still work for one release:
    they warn (DeprecationWarning) and set the matching `ReachConfig` field."""
    config = ReachConfig() if config is None else config
    if not isinstance(config, ReachConfig):
        raise TypeError(f"analyze(arm, config): config must be a ReachConfig, got {type(config).__name__}")
    legacy = {name: value for name, value in (("step", step), ("box", box), ("n_fk", n_fk), ("joint_axes", joint_axes),
                                              ("floor_z", floor_z), ("singular_tol", singular_tol), ("seed", seed),
                                              ("grid_shape", grid_shape), ("steps_across", steps_across),
                                              ("joint_cells", joint_cells)) if value is not _UNSET}
    if legacy:
        warnings.warn(f"analyze({', '.join(f'{k}=' for k in legacy)}) is deprecated: pass reach.ReachConfig({', '.join(f'{k}=...' for k in legacy)})",
                      DeprecationWarning, stacklevel=2)
        config = config.replace(**legacy)
    if points is not None:
        warnings.warn("analyze(points=...) is deprecated: pass positions=... (a PositionSet or a list of them)",
                      DeprecationWarning, stacklevel=2)
        positions = list(flatten(points)) + ([] if positions is None else list(flatten(positions)))
    if isinstance(config.grid_shape, str) and config.grid_shape not in ("auto", *GRID_SHAPES):
        raise ValueError(f"this config's grid generator {config.grid_shape!r} cannot be imported here: pass the function")

    sets = flatten([] if positions is None else positions)
    given_bubble = next((s for s in sets if s.name == BUBBLE), None)
    sets = [s for s in sets if s.name != BUBBLE]
    timings = {}
    t = time.perf_counter()
    cloud = fk_cloud(arm, config.n_fk, seed=config.seed)
    w_ref = float(np.nanpercentile(arm.manipulability(sample_joints(arm, 2000, config.seed)), 95)) if config.singular_tol > 0 else None
    cloud_code = arm.check(cloud.q, floor_z=config.floor_z, singular_tol=config.singular_tol, w_ref=w_ref)
    cloud_p = np.where(cloud.ok[:, None], cloud.T[:, :3, 3], np.nan)
    timings["fk_cloud"] = time.perf_counter() - t

    box_given = None if config.box is None else Box(*config.box)
    grid = grid_for_cloud(cloud.points, step=config.step, steps_across=config.steps_across, grid_shape=config.grid_shape,
                          box=box_given)
    grid_positions, grid_step, step_xyz, grid_dims, bbox = grid["positions"], grid["step"], grid["step_xyz"], grid["grid_dims"], grid["bbox"]
    shape, shape_counts, lattice, shape_auto = grid["shape"], grid["shape_counts"], grid["lattice"], grid["auto"]
    if given_bubble is not None:  # the caller's bubble generator made the grid (its own resolution, recorded)
        src = given_bubble.source
        grid_positions = given_bubble.positions
        step_xyz = list(given_bubble.step_xyz or step_xyz)
        grid_step = min(step_xyz)
        shape = _ShapeRecord(src.get("grid_shape", "box"), src.get("grid_shape_text", "given"), src.get("grid_shape_json", {}))
        shape_counts, lattice = src.get("grid_shape_points", {}), src.get("lattice", lattice)
        shape_auto = bool(src.get("grid_shape_auto", False))
        if "box" in src:
            bbox = Box(tuple(src["box"]["center"]), tuple(src["box"]["size"]))

    explicit_orientations = orientations is not None
    if orientations is None and arm.task != "position":
        orientations = config.orientation.build()
    recorded = config
    if explicit_orientations and arm.task != "position":
        recorded = config.replace(orientation=OrientationConfig.from_set(orientations))

    reach = None
    if arm.ik is not None and grid_dims <= arm.dof:
        t = time.perf_counter()
        reach = reach_map(arm, grid_positions, orientations, floor_z=config.floor_z, singular_tol=config.singular_tol, w_ref=w_ref,
                          progress=progress)
        timings["reach_map"] = time.perf_counter() - t

    axes_list = [tuple(a) for a in config.joint_axes] if config.joint_axes is not None else default_joint_axes(arm)
    t = time.perf_counter()
    maps = []
    for axes in axes_list:
        maps.append(joint_map(arm, axes, mode="slice", floor_z=config.floor_z, singular_tol=max(config.singular_tol, 0.02), w_ref=w_ref))
        if arm.dof > len(axes):
            maps.append(joint_map(arm, axes, mode="sweep", n=config.joint_cells, floor_z=config.floor_z,
                                  singular_tol=max(config.singular_tol, 0.02), w_ref=w_ref))
    timings["joint_maps"] = time.perf_counter() - t
    ranges = joint_ranges(arm, reach)

    set_maps = {}
    if sets:
        t = time.perf_counter()
        shared = None if arm.task == "position" else orientations
        set_maps = _solve_sets(arm, sets, shared, floor_z=config.floor_z, singular_tol=config.singular_tol, w_ref=w_ref, progress=progress)
        timings["point_sets"] = time.perf_counter() - t

    arm_info = {
        "name": arm.name,
        "joint_names": list(arm.joint_names),
        "lower": list(arm.lower),
        "upper": list(arm.upper),
        "task": arm.task,
        "description": arm.description,
        "torque_limits": None if arm.torque_limits is None else list(arm.torque_limits),
        "factory": arm.meta.get("factory"),
    }
    settings = {
        "step_m": float(grid_step),
        "step_xyz_m": [float(v) for v in step_xyz],
        "grid_shape": shape.kind,
        "grid_shape_auto": shape_auto,
        "grid_shape_text": shape.describe(),
        "grid_shape_points": shape_counts,
        "lattice": lattice,
        "grid_points": int(len(grid_positions)),
        "orientation": None if reach is None or reach.task == "position" else reach.orientations.resolution(),
    }
    out_config = {
        "step": grid_step,
        "settings": settings,
        "grid_shape": shape.to_json(),
        "box": {"center": list(bbox.center), "size": list(bbox.size)},
        "n_fk": config.n_fk,
        "floor_z": config.floor_z,
        "singular_tol": config.singular_tol,
        "w_ref": w_ref,
        "seed": config.seed,
        "orientations": None if reach is None else int(reach.n_orientations),
        "explicit_orientations": explicit_orientations,
    }
    return ReachResult(
        arm_info=arm_info,
        cloud_q=cloud.q,
        cloud_p=cloud_p,
        cloud_code=cloud_code,
        reach=reach,
        joint_maps=maps,
        ranges=ranges,
        config=out_config,
        timings=timings,
        arm=arm,
        point_sets={s.name: s for s in sets},
        set_maps=set_maps,
        reach_config=recorded,
    )


@dataclasses.dataclass(frozen=True)
class _ShapeRecord:
    """A grid shape read back from a `points.bubble` source (kind, its text, its JSON), for `config`."""

    kind: str
    text: str
    json: dict

    def describe(self) -> str:
        return self.text

    def to_json(self) -> dict:
        return self.json


def _solve_sets(arm: Arm, sets: list[PositionSet], shared: OrientationSet | None, *, floor_z=None, singular_tol: float = 0.0,
                w_ref=None, progress=None) -> dict[str, ReachMap]:
    """Every set through the one engine with the ONE shared orientation set. Each map's meta records the set's name,
    its generator and its step (the viewer draws it at that voxel size)."""
    out = {}
    for ps in sets:
        m = reach_map(arm, ps.positions, shared, floor_z=floor_z, singular_tol=singular_tol, w_ref=w_ref, progress=progress)
        meta = {**m.meta, "point_set": ps.name, "generator": ps.source.get("generator"), "kind": ps.kind}
        if ps.step:
            meta["step"] = ps.step
        out[ps.name] = dataclasses.replace(m, meta=meta)
    return out


def _drop_stale_sets(folder: Path, keep: set[str]) -> None:
    """Re-saving into a folder: a set file no longer in the index is this result's own old output, removed so the
    folder matches result.json (only `sets/**/*.reach.npz`, nothing else)."""
    root = folder / "sets"
    if not root.is_dir():
        return
    for path in root.rglob("*.reach.npz"):
        if path.relative_to(folder).as_posix() not in keep:
            path.unlink()



def settings_of(result) -> dict:
    """The settings a result was computed with (`config["settings"]`), rebuilt for a v1/v2 result from
    what it stored: the step, its bounding-box lattice and the orientation set read back."""
    cfg = result.config
    if "settings" in cfg:
        return cfg["settings"]
    reach = result.reach
    size = cfg.get("box", {}).get("size", [0, 0, 0])
    step = float(cfg.get("step") or 0.0)
    lattice = [int(np.ceil(s / step - 1e-9)) + 1 if s > 0 and step > 0 else 1 for s in size]
    return {
        "step_m": step,
        "grid_shape": "box",
        "grid_shape_auto": False,
        "grid_shape_text": "box (saved before grid shapes)",
        "grid_shape_points": {},
        "lattice": lattice,
        "grid_points": 0 if reach is None else int(reach.n_positions),
        "orientation": None if reach is None or reach.task == "position" else reach.orientations.resolution(),
    }


def default_joint_axes(arm: Arm) -> list[tuple[int, ...]]:
    """1 DOF: the line. 2 DOF: the whole picture. More: shoulder pitch x elbow (joints 1, 2)."""
    if arm.dof == 1:
        return [(0,)]
    if arm.dof == 2:
        return [(0, 1)]
    return [(1, 2)]


def _counts(codes: np.ndarray) -> dict[str, int]:
    vals, counts = np.unique(codes, return_counts=True)
    return {Code(int(v)).name: int(c) for v, c in zip(vals, counts)}


def _json_default(o):
    if isinstance(o, np.integer | np.floating):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
