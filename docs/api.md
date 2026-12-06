# robot_reach API — what exists today

Kinematics in, workspace out. An arm is its **forward kinematics (FK)** and **inverse kinematics (IK)**,
passed in as pure batched numpy functions, or built from a URDF / `RobotDescription`. `reach.analyze()`
computes once where the arm can go and which postures work, with one status code for every "why not".
The result is plain arrays on disk; the viser viewer shows it and recomputes on demand in its Python
backend; anything downstream reads the same arrays.

This page describes the API **as it is on `main`** (2026-12-06: named point sets, `robot_reach.generators`, the
"not tested" level and `checked_inverse` landed; then the core contract: `ReachConfig`, `PositionSet` x ONE
`OrientationSet` with its down direction, failure codes from robot_msgs, one schema convention; then the split: the
generators and both input types moved to robot_geometry_utils, placement / mounting to robot_placement, ready / rest /
goals / the pick viewer to robot_ready_pose). The worked example runs every call
below: [`notebooks/reach_worked_example.py`](../notebooks/reach_worked_example.py) (executed copy:
`reach_worked_example.ipynb`). What a typed downstream API could look like next is in
`docs/proposals/` and section G of `reports/reach-proposals-2026-11-23.html`; those are proposals, not code.

```text
 RobotDescription ─to_urdf_string()─┐
 URDF file / XML ───────────────────┼─> arm_from_urdf ─┐
 your fk(q), ik(T) ─────────────────┴──────────────────┴─> Arm ──> analyze(arm, ReachConfig) ──> ReachResult ──save()──> folder
                                                                                    │                     │
                                                         display() (viser) <────────┤        load() <─────┘
                                                         add_reach_map(server) <────┤
                                                         downstream: ReachMap arrays┘ (levels, workspace, solutions)
```

## 1. In: an `Arm`

```python
import robot_reach as reach

arm = reach.Arm(
    name="my_arm",
    joint_names=("q1", "q2", "q3"),
    lower=(-3.0, -1.0, -2.5),          # rad (m for prismatic)
    upper=(3.0, 2.0, 2.5),
    fk=my_fk,                          # (N, dof) -> (N, 4, 4), or ((N, 4, 4), ok (N,)) / ((N, 4, 4), code (N,))
    ik=my_ik,                          # (N, 4, 4) -> (q (N, S, dof), code (N, S)): EVERY IK solution, a Code each
    task="position",                   # "pose" (6-DOF) | "axis" (5-DOF, roll free) | "position"
)
```

| Field | Shape / type | Meaning |
|---|---|---|
| `fk` | `(N, dof) -> (N, 4, 4)` | base->tool pose; the tool's +Z is the approach axis; may also return a `Code` per posture (`SELF_COLLISION`, `FK_FAIL`, ...) |
| `ik` | `(N, 4, 4) -> (q (N, S, dof), code (N, S))` | all S IK solutions (2 for an elbow, 8 for a UR); unused slot = `Code.PAD`; a collision is a code here |
| `task` | `"pose" \| "axis" \| "position"` | what part of a target the arm is asked to match; no false 6-DOF claim |
| `skeleton` | `(N, dof) -> (N, K, 3)` | points to draw the arm |
| `mass_points`, `masses`, `torque_limits` | `(N, dof) -> (N, M, 3)`, kg, N·m | static gravity torque vs motor limit |
| `collision` | `(N, dof) -> (N,)` bool or `Code` | optional thin adapter for a separate checker, folded into the codes; None = not checked here |
| `configurations` | `IKConfigurations` | the questions that name the IK solutions (UR: shoulder × elbow × wrist) and `tag(q)` answering them from a posture |
| `singular` | `(N, dof) -> (N,)` bool | a mechanism's own singularity test (a five-bar's) |
| `plane` | point, normal | a planar arm; grids collapse onto it |
| `meshes`, `mesh_poses` | `ArmMesh` parts, `(N, dof) -> (N, M, 4, 4)` | posed geometry for clearance and footprint |
| `velocity_limits`, `acceleration_limits`, `friction` | per joint | readiness (time to a pose) and the limp rest |
| `meta["home"]`, `meta["factory"]` | | home posture; the recipe `load()` uses to rebuild the arm |

Convenience: `reach.Arm.from_scalar(name, joints, lower, upper, fk, ik)` wraps one-pose-at-a-time
functions (`fk(q) -> 4x4`, `ik(T) -> [q, ...]`).

Methods every consumer can call on an `Arm`: `forward(q) -> (T, ok)`, `inverse(T) -> (q, code)`
(both chunked), `check(q, floor_z=, singular_tol=) -> code`, `jacobian(q)` (N, 6, dof),
`manipulability(q)`, `gravity_torque(q)`, `surface(q)`, `within_limits(q)`, `dof`, `limits`.

**The library re-checks what it can from the maths alone**: joint limits (trying the ±2π twin of revolute
joints), the FK round trip, duplicate solutions, torque and singularity. A lazy solver cannot overclaim.

**Collision is reported by your FK/IK**, never computed here: return `Code.SELF_COLLISION`,
`Code.ENVIRONMENT_COLLISION` (or `Code.COLLISION`) per IK solution or per FK posture and every view
enumerates and colours it. `analyze(floor_z=)` is only a convenience floor for toy arms.

**The tool frame is whatever your FK/IK return**: reach is measured for it (add a gripper's TCP to the
chain and the map is the fingers'). One serial chain per `Arm` today; multiple chains are a planned
extension (each its own `Arm` until then).

### Built-in arms (`robot_reach.robots`)

`pendulum()` 1-DOF · `rr()` 2-DOF · `five_bar()` 2-DOF closed chain · `shoulder3()` 3-DOF ·
`ur5e()` 6-DOF closed-form IK, 8 IK solutions named by `configurations`. No floor: the UR arms are in free space.

### From a URDF or a RobotDescription (`robot_reach.urdf`)

```python
from robot_reach.urdf import analyze_chains, arm_from_description, arm_from_urdf, chains

chains(desc)                                  # [(base, tip, dof), ...]; desc = path, URDF XML, or a description
arm = arm_from_urdf("/abs/robot.urdf", "tool0")
arm = arm_from_description(desc, "tool0")     # duck-typed: only calls desc.to_urdf_string()
results = analyze_chains(desc, floor_z=0.0)   # {"tool0 (6 DOF)": ReachResult, ...}
```

FK from stdlib XML + numpy (revolute, continuous, prismatic, mimic). With no analytic IK, a batched
damped-least-squares IK runs from 8 seeds per target and merges duplicates, so several distinct
branches still come back (the worked example's 3-DOF URDF: 4 branches at one target). Pass `ik=` when
you have a closed form; it is several times faster.

## 2. Compute: `analyze()`

```python
result = reach.analyze(arm)                                   # = reach.analyze(arm, reach.ReachConfig())
result = reach.analyze(arm, config)                           # config: ReachConfig, how to compute; result.reach_config
result = reach.analyze(arm, config, positions=sets, orientations=O)   # explicit inputs: PositionSet(s) x ONE OrientationSet
```

**`ReachConfig`** (`robot_reach.config`, frozen; `to_json` / `from_json`; saved as result.json `config.reach_config`):

| Field | Default | Meaning |
|---|---|---|
| `step` | None | voxel step per axis (x, y, z), m; one number = every axis; None = longest FK side / `steps_across` |
| `steps_across` | None | grid steps along the FK cloud's longest side (18 in 3-D, 40 planar) when `step` is None |
| `grid_shape` | "auto" | "auto" (tightest of box / sphere / cylinder / hull), one of those, or a generator `(cloud (N,3), step (3,)) -> (P,3)` (recorded by `module:qualname`) |
| `box` | None | an authored (center, size) box instead of the FK bounds |
| `n_fk`, `seed` | 20 000, 0 | FK samples that bound the grid |
| `joint_axes`, `joint_cells` | None (`default_joint_axes`), 91 | the joint maps |
| `orientation` | `OrientationConfig()` | `down` (0,0,-1), `tilt_step_deg` 45, `roll_step_deg` 60, `max_tilt_deg` 180; `.build()` -> `OrientationSet` (22 x 6 = 132) |
| `floor_z`, `singular_tol` | None, 0.01 | toy floor plane; near-singular threshold |

`ReachConfig.from_legacy(config_dict, joint_maps)` is the upgrade path a result saved before it (v1-v3) loads through.
The old keyword arguments (`step=`, `steps_across=`, `grid_shape=`, `box=`, `n_fk=`, `joint_axes=`, `joint_cells=`,
`singular_tol=`, `seed=`, `floor_z=`, and `points=` for `positions=`) still work for one release: each warns
`DeprecationWarning` and sets the matching field.

1. **FK cloud** — sample joints, run FK, classify each sample. Works for any DOF (a pendulum's workspace
   is a circle no grid would hit) and bounds the grid, so nobody guesses an extent.
2. **Reach map** — the box's lattice kept inside the tightest of box / sphere / cylinder / convex hull
   (`grid_shape="auto"`, padded one step; `reach.sampling.fit_grid`) × one shared `OrientationSet` (22 approach
   directions × 6 rolls = 132), IK at every target, every IK solution kept with its final code and its IK
   configuration. `config["settings"]` records the step, grid shape, lattice and orientation steps.
3. **Joint maps** — the 2R picture for joint pairs: `slice` (others at home) and `sweep` (others
   sampled; value = fraction that works). 1-DOF: a line with its gravity torque.
4. **Joint ranges** — per joint, a 10° histogram of the working solutions' angles, against its limits.

Lower-level pieces are public too: `reach.fk_cloud`, `reach.reach_map(arm, positions, orientations)`,
`reach.checked_inverse(arm, T)` (one IK call with every re-check: what `reach_map` runs per chunk, and what
robot_ready_pose call), `reach.joint_map`, `reach.joint_ranges`, `reach.Box`, `reach.OrientationSet.sample(approach=...)`,
`reach.OrientationSet.from_rotations(R, down=)`.

### 2b. Named position sets (`robot_reach.points`)

Generators make positions; one analysis asks every orientation at every one of them. A `PositionSet` is named
positions (P, 3), nothing else (`PointSet` is its deprecated alias for one release). The analysis' ONE
`OrientationSet` is asked at every position of every set; there is no per-set or per-pose orientation (removed
2026-12-06: `points.pose`, `points.poses`, `from_interests(as_pose=)`). Every set goes through the same engine and
re-checks as the bubble, one `ReachMap` each.

```python
from robot_reach import points

result = reach.analyze(arm, config, positions=[
    points.lattice("belt", belt, step=0.025),                 # a region, re-analysed densely (a Box, or pose= for a posed box)
    points.point("drop_bin", (0.30, -0.45, 0.30)),            # one position (or several)
    *points.from_named_poses(named_poses, arm),               # robot_msgs NamedPose: its tool position (a joint one via FK)
    *points.from_interests(description, base_from_world),     # PointOfInterest -> point, RegionOfInterest -> lattice
], orientations=reach.OrientationSet.sample(down=(0, 0, -1)))
result.points["belt"]                  # ReachMap; result.points["bubble"] is result.reach
result.point_set("belt").source        # provenance: {"generator": "lattice", "box": ..., "step_m": 0.025}
result.set_summary("drop_bin")         # {"points": 1, "orientations": 132, "share_at_least": {...}, ...}
result.workspace("belt")               # ReachableWorkspace at the set's own voxel
more = result.with_points(points.lattice("belt_fine", belt, step=0.010))   # a NEW result (add_points: alias)
```

| Name | Returns | Notes |
|---|---|---|
| `PositionSet(name, positions, source={})` | | `step` (smallest axis), `step_xyz`; `kind` is "points" ("pose" only for a set read from a file saved before 2026-12-06) |
| `points.bubble(arm, *, step=, steps_across=, grid_shape=, box=, n_fk=, seed=)` | `PositionSet` "bubble" | exactly `analyze()`'s grid; passed in `positions=` it IS the grid |
| `points.lattice(name, box, step, *, pose=None)` | `PositionSet` | `Box.grid(step)`, or the box posed by a 4x4 |
| `points.point(name, xyz)` | `PositionSet` | one (3,) or several (N, 3) positions |
| `points.from_named_poses(named, arm, prefix="named")`, `points.from_interests(desc, base_from_parent, step=)` | list | duck-typed; robot_reach imports neither type; a pose's orientation is kept in `source` only |
| `analyze(arm, config, positions=[...], orientations=O)` | `ReachResult` | the sets solved after the bubble, the same ONE orientation set and tolerances |
| `ReachResult.points` / `.point_set(name)` / `.set_summary(name)` / `.reach_config` | dict / `PositionSet` / dict / `ReachConfig` | |
| `ReachResult.with_points(*sets)` (`add_points`) | `ReachResult` | new result, same name replaces; needs the live arm |
| `ReachResult.workspace(name="bubble")` | `ReachableWorkspace` | |

Names are file paths under `sets/`: letters, digits, `_ - + . space`, `/` groups (`pick/01`).

### 2c. Generators and the two input types (`robot_geometry_utils`, re-exported)

Since 2026-12-06 their own package, **robot_geometry_utils** (Zach: "Pure numpy things with typed boundaries… the right
package name is like robot_geometry_utils"): the generators (`frames`, `orientations`, `points`) and the types
`PositionSet` and `OrientationSet`. robot_reach depends on it and re-exports it: `robot_reach.generators` is the same
modules, `reach.PositionSet` / `reach.OrientationSet` the same classes. Pure numpy: arrays in, arrays out; no import
outside numpy and the stdlib's math / re / collections / dataclasses / typing, no I/O, clock, global state or writes
into arguments (its `tests/test_purity.py`: an ast walk that is mutation-tested). The numbers are bit-identical to
before both moves (golden values frozen from `main` @ ec659fe, checked in both repos).

```python
from robot_geometry_utils import frames, orientations, points      # == robot_reach.generators

belt = points.posed(points.box_lattice((0.4, 0.8, 0.0), step=0.025), belt_pose)                  # (P, 3)
rings = orientations.tilt_rings(approach=(0, 0, -1), tilt_step_deg=45, max_tilt_deg=90)          # directions, tilt
R = frames.frames_from_axis(rings.directions, orientations.rolls(6))                             # (D * 6, 3, 3)
anchors = orientations.view_rotations(300, 12)          # graspnet's grasp anchors (approach in column 0), bit for bit
reach.OrientationSet.from_rotations(frames.frames_from_axis(-orientations.fibonacci_directions(64), orientations.rolls(6)))
```

`frames`: `unit`, `frames_from_axis`, `rotations_about_axis`, `rodrigues`, `plane_basis`, `angle_to`, `pose`, `poses` ·
`orientations`: `tilt_rings`, `rolls`, `rolls_every`, `fibonacci_directions`, `within_angle`, `tilt_and_roll`,
`view_rotations` · `points`: `box_lattice`, `posed`, `in_box`, `surface_grid`, `in_sphere`, `sphere_lattice`,
`shell_lattice`, `sphere_surface`, `voxel_keys`, `Shape`, `fit_shapes`, `fit_lattice`. Roll / pitch / yaw matrices
come from robot_msgs' `euler_to_matrix` (bit-identical), except `urdf.py`, which stays stdlib + numpy.

## 3. Store and reload: the result log

```python
folder = result.save("out/ur5e")              # result.json + reach.reach.npz + cloud.npz + joint_maps.npz (+ sets/<name>.reach.npz)
result.reach_config                           # the ReachConfig it was computed with (rebuilt for a v1-v3 result)
result = reach.load("out/ur5e")               # the arm is rebuilt from meta["factory"] when it has one
result.summary()                              # plain dict: counts, codes, levels, timings
```

Named sets are `sets/<name>.reach.npz` (an ordinary reach map file each) and a `"point_sets"` index in result.json.

**Readable forever.** One schema convention for every core file, `robot_reach.<kind>.v<N>` (`robot_reach.schema`:
`name`, `parse`, `version_of`), and every loader accepts every older version through an explicit upgrade function:

| File | Now | Older, read through |
|---|---|---|
| result.json | `robot_reach.result.v4` (adds `config.reach_config`, `settings.step_xyz_m`; no pose sets) | v1-v3: `analyze._upgrade_result` (`ReachConfig.from_legacy`; a v3 pose set reads back as legacy `kind == "pose"`) |
| *.reach.npz | `robot_reach.reach_map.v3` (the set's `subset_*` masks always, `meta.codes` = {name: int}) | v1-v2: `reach._upgrade_reach_map` (masks from tilt, today's code ints, unchanged since v1) |
| region spec | `robot_reach.region.v1` | - |
| *.npz sampler | `robot_reach.pose_sampler.v1` | - |

A newer version than the code knows is refused, never guessed. tests/fixtures/saved/ holds files written by the
previous code (main @ 181c795: result.v3 with a pose set, reach_map.v2, region.v1, pose_sampler.v1) and
tests/test_saved_formats.py loads each and checks the numbers main read back from them. Pickle-free: readable without
the code. (mounting / ready / goals keep their own strings; they left for robot_placement / robot_ready_pose on 2026-12-06.)

## 4. Out: what a downstream consumer reads

`ReachResult` holds `reach` (a `ReachMap`, or None for a curve workspace), `joint_maps`, `ranges`,
`cloud_q` / `cloud_p` / `cloud_code`, `config`, `timings` and the live `arm`.

**`ReachMap`** — the Cartesian answer:

| Member | Shape | Meaning |
|---|---|---|
| `positions` | (P, 3) | grid points, arm base frame, m |
| `orientations.R` | (O, 3, 3) | one orientation set shared by every point |
| `code` | (P, O, S) int8 | final `Code` per IK branch |
| `sol_index`, `sol_q` | (K,), (K, dof) | every OK IK solution: flat index into (P, O, S), and its joints |
| `sol_config`, `configurations` | (K,) uint8, `IKConfigurations` | each solution's IK configuration (from its posture), and the questions |
| `filtered(allowed)` | `ReachMap` | only the allowed IK configurations: `m.filtered(m.configurations.allowed(elbow="up"))` |
| `n_solutions` | (P, O) | count of OK IK solutions |
| `valid_mask`, `reach_scores` | (P, O), (P,) | bam_reach v1 field names, kept |
| `joint_solutions` | (P, O, dof) | first OK solution per pose, NaN if none (v1's shape; robot_trajectories duck-types it) |
| `levels(threshold=1.0)` | (P,) | workspace level as an int key of `LEVEL_NAMES`: 0 unreachable, 3 reachable, 4 top-down, 5 hemisphere, 6 dexterous; never past an untested level |
| `untested_levels()` | tuple | the levels the orientation set cannot judge (its subset is empty), from the first one on: `()` for the default set, `(4, 5, 6)` for a Fibonacci set with no exact "down" |
| `workspace(kind, threshold=1.0)` | (P,) bool | `reachable` · `four_dof` (top-down) · `hemisphere` · `dexterous` |
| `score(kind)` | (P,) | fraction of that kind's orientations reachable |
| `solutions(p)` | list | every OK `(orientation index, solver slot, q)` at point p (`solution_configs(p)`: their configurations) |
| `target(p, o)` | (4, 4) | the pose a solution reaches |
| `code_counts()` | dict | branches per code |

Workspaces, by name (`reach.LEVEL_NAMES`): **reachable** (at least one orientation works) · **top-down**
(straight down along the approach axis at every yaw) · **hemisphere** (every approach in the hemisphere,
every roll) · **dexterous** (every sampled orientation). Nested: each includes the next. All four are
masks over one map.

The levels read the orientation set's masks, computed ONCE when the set is made (`OrientationSet.masks`,
`.subset("top_down" | "hemisphere" | "dexterous")`, `.tested(name)`), from its **down direction** (`OrientationSet.down`,
saved as `approach`): by default top-down = tilt 0 from down, hemisphere = tilt ≤ 90°, dexterous = all.
`OrientationSet.from_rotations(R, down=, subsets=None)` builds a set from any generator's rotations (tilt and roll read
back); an EMPTY subset means
**not tested**: that level and every one above it are never claimed, `workspace(kind)` is False, `score(kind)` is NaN and
the legend says "not tested". (Before 2026-12-06, a Fibonacci set promoted hemisphere points to top-down.)

**`Code`** (`reach.Code`, `reach.CODE_LABELS`, `reach.CODE_COLORS`) — one vocabulary for every view, and it is
robot_msgs': every failure code IS one `robot_msgs.manipulation.IKFailure` member (`reach.codes.FAILURES`, 1:1,
tests/test_contract.py), reachable by its robot_msgs name as an alias of the same int. `Code` stays the int8 the files
store.

| `Code` (int) | robot_msgs `IKFailure` | |
|---|---|---|
| `OK` (0) | - | the only good one |
| `NO_SOLUTION` (1) | `UNREACHABLE` | IK found nothing |
| `JOINT_LIMIT` (2) | `JOINT_LIMITS` | after trying the ±2π twin |
| `SINGULAR` (3) | `NEAR_SINGULARITY` | |
| `COLLISION` (4) | `COLLISION` | side unknown (a bool adapter) |
| `TORQUE_LIMIT` (5) | `TORQUE_LIMITS` | static gravity torque |
| `FK_MISMATCH` (6) | `FK_MISMATCH` | the round trip: the solver lied |
| `FK_FAIL` (7) | `LINKAGE_NON_CLOSURE` | linkage cannot close |
| `SELF_COLLISION` (8) | `SELF_COLLISION` | returned by your IK/FK |
| `ENVIRONMENT_COLLISION` (9) | `SCENE_COLLISION` | returned by your IK/FK (or the toy floor) |
| `EXCLUDED` (10) | - | a filtered-out IK configuration, in memory only |
| `PAD` (-1) | - | unused or duplicate solution slot |

`code.failure`, `Code.from_failure(IKFailure.X)`, `Code.parse(int | name | robot_msgs name | value)`;
`reach.codes.is_collision`. Needs robot-msgs ≥ 0.23.0 (`TORQUE_LIMITS`, `COLLISION`, `FK_MISMATCH` were added there).

Typical downstream queries today are a few lines of numpy over these arrays (worked example §4-5):

```python
m = reach.load("out/ur5e").reach
hemi = np.flatnonzero(m.workspace("hemisphere"))             # sample a workspace
p = np.random.default_rng(0).choice(hemi)
for o, slot, q in m.solutions(p): ...                        # every IK solution there
belt = reach.Box(center=(0.6, 0, 0.15), size=(0.5, 0.8, 0.2))
over_belt = belt.contains(m.positions) & m.workspace("four_dof")  # top-down pickable over the belt
fine = reach.reach_map(arm, belt.grid(0.05), reach.OrientationSet.sample())   # finer map of one volume
```

### 4b. The workspace API: regions you sample from (`robot_reach.workspace`)

Zach's pick P1 (proposals round 2, G′), made general underneath (2026-11-24).

```python
ws = result.workspace()                       # ReachableWorkspace(chain, frame, positions, rotations, every checked IK solution)
ws.dexterous.sample(n, rng)                   # PoseSamples (n,)
ws.hemisphere.inside(belt).only(elbow="up").sample_pairs(n, rng)   # (n, 2)
ws.regions["dexterous"] == ws.region("dexterous") == ws.dexterous  # attributes are aliases
ws.regions.register("belt_pick", ws.top_down.inside(belt))         # then ws.belt_pick, ws.top_down.belt_pick
```

| Call | Returns | Notes |
|---|---|---|
| `ReachResult.workspace(*, frame="base_link", base_xyz=(0,0,0))` | `ReachableWorkspace` | also `ReachableWorkspace.from_reach_map(m, voxel_size=)` |
| `ws.regions` | `Regions` (Mapping) | `[name]`, iteration, `.register(name, region, *, parent=None)`, `.parent(name)`, `.children(name)` |
| `ws.region(name)`, `ws.full/.reachable/.top_down/.hemisphere/.dexterous`, `ws.<registered>` | `WorkspaceRegion` | built-ins nest in that order |
| `ws.only(allowed=None, **choices)` | `ReachableWorkspace` | same as filtering every region |
| `ws.from_spec(spec)` | `WorkspaceRegion` | rebuilds a `spec()` (box / cylinder zones) |
| `region.inside(zone)` | region | zone = anything with `contains(points)`: `reach.Box`, `reach.Cylinder` |
| `region.only(allowed=None, **choices)` | region | `elbow="up"`, `wrist=("J5+","J5−")`; membership re-judged; unknown question → ValueError |
| `region.within(deg)` | region | only orientations within `deg` of straight down |
| `region.regions`, `region.region(name)`, `region.<sub>` | regions | registered sub-regions, carrying this region's filters |
| `region.sample(n, rng)` / `.sample_pairs(n, rng, *, same_configuration=True)` / `.sample_waypoints(n, k, rng, ...)` | `PoseSamples` | uniform over poses; k distinct poses per draw |
| `region.contains(points)` | (N,) bool | the grid voxel the point falls in |
| `region.nearest_ok_pose(T, *, m_per_rad=0.1)` | `NearestPose(pose, q, distance_m, angle_deg, configuration)` | T is 4x4 or a position |
| `region.spec()` | dict (JSON) | schema `robot_reach.region.v1` |
| `region.to_sampler(*, same_configuration=True)` | `PoseSampler` | draw-only; `.save(path)` / `PoseSampler.load(path)` |
| `region.as_reach_map_like()` | namespace | robot_trajectories' duck type: `joint_names, joint_solutions, valid_mask, reach_scores` |
| `len(region)`, `.positions`, `.voxel_mask`, `.n_solutions`, `.count_by_configuration()` | | |

`PoseSamples`: `pose (...,4,4)`, `q (...,dof)`, `configuration`, `configuration_name(*i)`, and at the edge
`poses()` → `robot_msgs.geometry.Pose` list, `joint_states()` → `robot_msgs.sensor.JointState` list.
One chain is implemented; a workspace records its chain, frame and base placement so a cell of several
chains can be added without changing the region type.


## 5. Look: viser

```python
result.display()                              # blocks; the viewer recomputes live in Python
from robot_reach.overlay import add_reach_map
overlay = add_reach_map(server, result.reach, parent_frame="/cell/robot_1")   # into anyone's viser scene
overlay.kind = "four_dof"; overlay.update(colormap="magma", reverse=True); overlay.visible = False
```

`overlay.py` imports nothing from viser and works on viser 1.0.16 and 1.1.1. CLI:
`python -m robot_reach examples | urdf <path> | rest <spec> [--solve]`.

The viewer's panels follow the pipeline (2026-12-06):

- **Points** (what is asked): the generator (FK-fit auto / box / sphere / cylinder / hull, or *your box*), the voxel step
  per axis, and the orientation set (down direction, tilt step, roll step, angles up to). The fields ARE a `ReachConfig`
  (`viewer_state.PointsFields.to_config`, the Python shown under them); **Compute** runs `analyze(arm, config)`. The box
  gizmo (moves and tilts in 3-D) adds a named set: **Add box set** (`points.lattice(..., pose=)`) or **Add point**
  (`points.point`), through `result.with_points`. One checkbox per named set; every set's voxels are clickable.
- **Workspace** (how it is shown): colour by workspace / IK solutions / fraction / consistency, a legend list (click a bin
  to hide it), **Cut**, **Blob**, **FK cloud**; and colour by **failure reason**: the reach map hides, every failing point
  is a voxel in `failures.FAILURE_COLORS` (no reason near-white) by its dominant reason (closest to working, or most
  common), one legend row per reason to hide it; **Holes only** keeps the failing points the workspace encloses
  (`holes.find_holes`: per layer, or 3-D voids; pure numpy).
- **Selected point**: two steppers (`viewer_state.PointAnswers`, read from the stored `code` (P, O, S), no IK run).
  **Step orientation** keeps the IK configuration and walks the orientations it works at (`3/16`); **Step IK solution**
  keeps the orientation and walks every answer there (`2/8`), rejected ones too with their robot_msgs `IKFailure` name and
  plain words, drawn as a red ghost when the solver returns joints for them (asked for that one target, only to draw it).
- **Joint space** (open by default): the arm's (q_i, q_j) is ringed on the picture; a click on it (or two typed angles)
  poses the arm there and marks its tool point in 3-D.
- **Jog**: sliders; a **Tool dragger** (viser's transform control on the TCP: IK follows, the working solution nearest
  the current joints, else the reason); a stepper over every IK solution at the tool pose.
- **Sampling**: send the arm to checked poses, `result.workspace(set).<region>[.inside(box)][.only(...)]` then `.sample` or
  `.nearest_ok_pose`; the steppers then walk from that pose.

`docs/shoot_viewer.py` drives all of it in headless Chrome with real clicks and drags (screenshots: `docs/media/viewer/`).

### 5b. Compare finished analyses (`robot_reach.compare`, `robot_reach.compare_viewer`)

```python
cmp = reach.compare([res_a, "out/ur10e"], poses={"ur10e": (1.2, 0, 0, 0, 0, 0)})   # -> Comparison; never analyses
cmp.set_level("top_down"); cmp.set_pose(name, pose6)                # one level for all (lock step); a base pose
cmp.volumes(level=None) -> {name: m³}                               # the level's voxels × step³, own grid
cmp.box_coverage(Box, step=0.025) -> Coverage                       # robots × levels, fraction of the box's points
cmp.section("y", 0.0) -> {"outlines": {name: (M, 2, 3)}, "images", "edge_error"}
cmp.shell(name, level=None, smooth=0) -> (verts, faces)             # base frame; exact volume when smooth=0
cmp.edge_error() -> {name: m}                                       # worst snap to a voxel centre; 0 = exact
cmp.display()                                                       # CompareViewer (viser)
plots.outline_atlas(cmp) -> Figure                                  # levels as columns; top / side / volume rows
```

Pure numpy (`compare.py`); its judgement is robot_placement's `covered_mask` (copied, so robot_reach does not depend on
its add-on; robot_placement's tests/test_agreements.py keeps the two equal): world point → base frame → nearest voxel; oriented levels against the world's down. From a result it
reads only `reach.positions`, `reach.valid_mask`, `reach.orientations.R`, `reach.task` and `config["step"]`.
CLI: `python -m robot_reach compare <result_dir> <result_dir> ... [--pose name=x,y,z[,r,p,y]] [--box w,l,h --centre
x,y,z] [--level L] [--no-view]` (m, deg).

## 6. Add-ons: placement and ready / rest poses (their own packages)

Moved out on 2026-12-06 (Zach: "robot reach can stand by itself; the ready pose solvers are an add-on"); each imports
robot_reach, never the reverse. `import robot_reach.placement` (or `.mounting`, `.ready`, `.rest`, `.goals`,
`.pick_viewer`, `.camera_view`, their viewers) raises an ImportError naming the new home, and `python -m robot_reach
placement | mounting | ready | rest` says which command replaced it.

- **robot_placement**: `placement.optimise(ReachGrid.from_result(result), WorkBox(...), params=..., kind=...)` → the
  base pose covering the most of a box; `mounting` → a planar arm's mounting height over a belt.
  `python -m robot_placement`.
- **robot_ready_pose**: `ready.ready_poses(description, zone, camera=)` → {use case: NamedPose};
  `goals.solve(study, PoseGoal(...))` → gates, Pareto set, pick, `goals.to_named_pose(record)`. `python -m robot_ready_pose`.

## robot_msgs: types used and produced

robot_reach's core (FK, IK, the reach map, the result log) speaks **numpy arrays**: 4×4 homogeneous
poses and joint vectors in radians, SI. It is the shared vocabulary only at these seams today:

| robot_msgs name | Direction | Where | What for |
|---|---|---|---|
| `manipulation.NamedPose` | consumed (duck-typed) | `points.from_named_poses` | a named pose's tool position as a position set |
| `geometry.rotations.quat_from_matrix`, `xyzw_to_wxyz` | used | `viewer.py` | rotation matrix → viser's wxyz quaternion for posing meshes |

(NamedPose is *produced* by the add-on robot_ready_pose: `goals.to_named_pose(record)`, `ready.ready_poses`.)

Not robot_msgs, but the kinematics input: **`RobotDescription`** (bam_robot_descriptions, in bam_ws) is
duck-typed through `to_urdf_string()`; robot_reach never imports it.

A consumer that wants messages for a reach solution builds them from the arrays (worked example §7):
`robot_msgs.geometry.Pose.from_matrix(m.target(p, o))`, `robot_msgs.sensor.JointState(name=m.joint_names,
position=q)`, `robot_msgs.manipulation.NamedPose(...)`. `PoseSamples.poses()` / `.joint_states()` return `Pose` / `JointState` (§4b). Not in robot_msgs yet: a
`manipulation.ReachableWorkspace` message holding §4b's arrays, with `WorkspaceRegion.spec()` as its query data.

## Run it

```bash
uv run --project /home/bam/robot_reach --extra viz python /home/bam/robot_reach/notebooks/reach_worked_example.py
```
