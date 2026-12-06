# robot_reach — BAM Reach v2

**Landing page: https://zacharyyamaoka.github.io/robot_reach/** (quickstart with its real output, the viewer, robot placement and ready poses, recorded from the running viewers).

Reachability of any arm, in **Cartesian space** and **joint space**, from FK and IK passed in as
pure functions. Compute once, save the result, look at it in viser any time later.

```bash
uv run --project /home/bam/robot_reach python -m robot_reach examples
```

Opens one viewer with seven arms behind an **Arm** dropdown: a 1-DOF pendulum, a 2-DOF RR, a 2-DOF
five-bar, a 3-DOF shoulder (yaw + RR), a 6-DOF UR5e (closed form, skeleton) and two arms loaded from
stock URDFs with their meshes: **ur5e (URDF)** and **ur5e + 2F-85 (URDF)** (the Robotiq 2F-85 on
`tool0`; the reach is of its TCP, 0.150 m along the gripper, mid finger pad). Click a voxel to put the
arm there, then **Next ▶** walks every (orientation, IK solution) that works at that point; Esc or a
click on empty space deselects.

The gallery computes on a coarse grid so the first launch is quick (all seven arms, measured
2026-11-23: see *Timing* below); the Workspace panel's settings card recomputes any arm finer in place.

The URDF arms read robotdescription.com's gallery builds in place (`examples.UR5E_URDF`,
`ROBOTIQ_2F85_URDF`; env `ROBOT_REACH_UR5E_URDF` / `ROBOT_REACH_ROBOTIQ_2F85_URDF`). Their first run
takes ~10-20 s each on the gallery's coarse grid (numeric IK), then is reused from `out/`. UR's visual meshes are `.dae`, which
trimesh reads only with pycollada, so run with `--with pycollada` for them; without it the viewer
draws the URDF collision meshes and says so:

```bash
uv run --project /home/bam/robot_reach --extra viz --with pycollada python -m robot_reach examples --arm "ur5e (URDF)"
```

## The API

```python
import robot_reach as reach
from robot_reach.robots import ur5e

result = reach.analyze(ur5e())              # FK cloud + reach map + joint maps + joint ranges
result.save("out/ur5e")                     # the result log: npz + result.json, no pickle
reach.load("out/ur5e").display()            # viser; the arm is rebuilt from its recorded factory

config = reach.ReachConfig(                 # HOW to compute, one frozen value (defaults = analyze(arm))
    step=(0.05, 0.05, 0.025),               # voxel step per axis, m (one number = every axis)
    grid_shape="auto",                      # auto | box | sphere | cylinder | hull | your generator(cloud, step)
    n_fk=20_000, joint_axes=((1, 2),), joint_cells=91,
    orientation=reach.OrientationConfig(down=(0, 0, -1), tilt_step_deg=45, roll_step_deg=60, max_tilt_deg=180),
)
result = reach.analyze(ur5e(), config)      # result.reach_config == config, saved in result.json
```

An analysis has two typed inputs: a `PositionSet` (or several named ones) and ONE `OrientationSet`, and it asks
**every orientation at every position**. By default both come from the config (the bubble: the FK cloud's fitted
grid; `config.orientation.build()`); pass them to say exactly what to ask:
`reach.analyze(arm, config, positions=points.lattice("belt", belt, 0.025), orientations=reach.OrientationSet.sample())`.
The `OrientationSet` carries the **down direction** (`.down`) that defines top-down and hemisphere; their masks are
computed once per set (`.masks`). A different orientation set is a different analysis. The old keyword arguments
(`analyze(arm, step=, n_fk=, ..., points=)`) still work for one release with a `DeprecationWarning`.

Your own arm is two batched functions:

```python
arm = reach.Arm(
    name="my_arm",
    joint_names=("q1", "q2", "q3"),
    lower=(-3.0, -1.0, -2.5),
    upper=(3.0, 2.0, 2.5),
    fk=my_fk,      # (N, dof) -> (N, 4, 4)   [or ((N,4,4), ok) / ((N,4,4), code) when FK can fail]
    ik=my_ik,      # (N, 4, 4) -> (q (N, S, dof), code (N, S))   every IK solution, a Code each
    task="position",                       # "pose" (6-DOF), "axis" (5-DOF), "position"
)
```

One-pose-at-a-time functions work too: `reach.Arm.from_scalar(name, joints, lower, upper, fk, ik)`.
Optional hooks: `skeleton` (points to draw), `mass_points` + `masses` + `torque_limits` (static
gravity torque), `singular` (a mechanism's own singularity test), `configurations` (names the IK
solutions, below), `collision` (a thin adapter, below), `meta["home"]`,
`velocity_limits` + `acceleration_limits` + `friction` (per joint: how fast a pose is reached, what holds a
joint with its torque off), and
`meshes` + `mesh_poses` (rigid `ArmMesh` parts posed per q: `arm.surface(q)` gives dense points for
clearance and footprint, where the skeleton has no thickness).

The library re-checks what it can from the maths alone: joint limits (trying the ±2π twin of revolute
joints), the FK round trip, duplicate solutions, torque and singularity. A lazy solver cannot overclaim.

**Collision is your FK/IK's job.** robot_reach has no collision model; it enumerates and colours the
reasons it is handed. Your IK returns `Code.SELF_COLLISION` / `Code.ENVIRONMENT_COLLISION` (or plain
`Code.COLLISION`) for a solution, your FK returns them per posture (`fk(q) -> (T, code)`), and every view
shows them. `Arm.collision` is an optional thin adapter for a separate checker (`(N, dof) -> bool` or
codes), folded into the same codes. `ReachConfig(floor_z=)` is a convenience floor plane for toy arms
(environment collision on the skeleton's points); the UR examples have none: the arm is in free space.

**The failure vocabulary is robot_msgs'.** Every failure `Code` is one `robot_msgs.manipulation.IKFailure` member,
1:1 (`reach.codes.FAILURES`): `Code.NO_SOLUTION.failure is IKFailure.UNREACHABLE`, `Code.FK_FAIL` is
`LINKAGE_NON_CLOSURE`, `Code.ENVIRONMENT_COLLISION` is `SCENE_COLLISION`, and each answers to its robot_msgs name too
(`Code.UNREACHABLE is Code.NO_SOLUTION`). `Code` stays the int8 a map stores (unchanged since the first file format);
`OK`, `PAD` (unused / duplicate slot) and `EXCLUDED` (filtered out, in memory) are not failures. Needs robot-msgs ≥ 0.23.

**The TCP is whatever your FK/IK return.** Reach is measured for that frame: the `ur5e + 2F-85` example's
FK ends at the gripper's `tcp` link, so its map is the fingers', not the flange's. One serial chain per
`Arm` today; several chains (two arms, an arm and a leg) are a planned extension, each its own `Arm` until then.

**IK configurations.** An arm may name what tells its IK solutions apart (`Arm.configurations`, a
`robot_reach.configurations.IKConfigurations`): the UR5e's are shoulder front/back × elbow up/down × wrist
J5+/J5− (a UR URDF gets them too). Every working solution is tagged from its own posture, never from the
solver's slot (the closed-form slot's elbow sign flips meaning with the shoulder), saved as
`ReachMap.sol_config`, and `ReachMap.filtered(cfg.allowed(elbow="up"))` is the map with only those.

## Downstream: sample a workspace

```python
ws = reach.load("out/ur5e").workspace()                           # a ReachableWorkspace
ws.dexterous.sample(3, rng)                                       # PoseSamples: pose (3,4,4), q, configuration
belt = reach.Box(center=(0.5, 0.0, 0.2), size=(0.4, 0.6, 0.2))
ws.hemisphere.inside(belt).only(elbow="up").sample_pairs(100, rng)   # (100, 2): A -> B, one IK configuration
ws.regions.register("steep", ws.hemisphere.within(30))            # now ws.steep, ws.regions["steep"]
```

One region type (`WorkspaceRegion`); the levels full ⊃ reachable ⊃ top_down ⊃ hemisphere ⊃ dexterous are
the built-in entries of a registry, and the attributes are aliases onto it. Filters (`inside`, `only`,
`within`) return regions; `only` re-judges membership, so a filter never overclaims. Every pose handed out
is one IK actually solved and the library checked. Details: docs/api.md §4b.

## Named position sets: a dense belt, a drop point

```python
from robot_reach import points

result = reach.analyze(ur5e(), positions=[
    points.lattice("belt", reach.Box(center=(0.70, 0.0, 0.0), size=(0.4, 0.8, 0.2)), step=0.025),  # re-analysed densely
    points.point("drop_bin", (0.30, -0.45, 0.30)),          # one position (or several)
], orientations=reach.OrientationSet.sample(down=(0, 0, -1)))   # ONE set, asked at every position of every set
result.points["belt"].levels()                              # one ReachMap per named set; "bubble" is result.reach
result.workspace("belt").top_down.only(elbow="up").sample_pairs(100, rng)
more = result.with_points(points.point("drop_bin_2", (0.30, 0.45, 0.30)))   # a NEW result (add_points: alias)
result.save("out/ur5e")                                     # + sets/belt.reach.npz, sets/drop_bin.reach.npz
```

A `PositionSet` (was `PointSet`, a deprecated alias for one release) is named positions, nothing else: every set is
asked the analysis' ONE orientation set (a different orientation set is a different analysis). There is no pose with
its own orientation (`points.pose` / `poses` / `from_interests(as_pose=)` were removed on 2026-12-06; a result saved
with one still loads and shows it). Every set goes through the same re-checks as the bubble (`reach.checked_inverse`).
Generators: `points.bubble` (exactly `analyze()`'s grid), `lattice`, `point`, `from_named_poses` (robot_msgs
`NamedPose`: its tool position), `from_interests` (a description's points / regions of interest). The viewer's
Points panel gets one checkbox per set. Why it matters, measured on the
UR5e: at the edge of reach the coarse bubble's nearest-voxel answer and a dense 25 mm belt disagree on ~5 % of the belt,
in both directions (`docs/proposals/point_sets.py`).

The point and orientation generators themselves are pure numpy in `robot_reach.generators` (`frames`, `orientations`,
`points`; importable without the rest of the package's types), and `OrientationSet.from_rotations(R)` turns any
generator's rotations into a set the engine can level: a level whose orientations the set never tested (a Fibonacci set
has no exact "down") is reported **not tested**, never claimed. Details: docs/api.md §2b-2c.

## What you see

**Cartesian.** Grid points (bounded by the FK cloud, so nobody guesses the extent) × one shared
orientation set (22 approach directions × 6 rolls = 132 by default). The grid is the FK cloud's
bounding-box lattice kept inside the tightest of four shapes (box, sphere, cylinder, convex hull), padded by
one voxel, so every FK point is inside and no IK is spent on corners (UR5e: 1,420 points instead of the box's
2,197). Every point gets a workspace level:

| Workspace | Meaning |
|---|---|
| reachable | at least one orientation works |
| top-down | straight down along the approach axis, at every yaw (top-down picking) |
| hemisphere | every approach in the hemisphere around the approach axis, every roll |
| dexterous | every sampled orientation |

Nested: each includes the next. All four are masks over one map. The approach direction is yours
(`OrientationSet.sample(approach=...)`, or the Points panel's down direction in the viewer).

**Joint space.** The 2R picture for any pair of joints: **slice** (others held at home) or **sweep**
(each cell = 48 postures of the other joints, uniform over their full limits or over ranges you pick
in the viewer's **Sweep: other joints' ranges**). A sweep cell is, worst first: *always singular*,
*always collision* (every posture fails that way: the two joints alone decide it, like a collision
matrix), *never OK* (pale: its worst failure, singular › collision › other), *OK for some* (shade =
share of postures), *OK for all*. A 1-DOF arm gets a line with its gravity torque against the motor
limit. Plus **joint ranges**: one histogram per joint (10° bins, bar height = share of the working IK
solutions at that angle, the grey band = the limits). Every joint name carries its chain index:
`shoulder_lift_joint (J2)`.

**Codes** (one vocabulary for every view): OK, no IK solution, outside joint limits, singular,
collision, self-collision, environment collision, over torque limit, FK(IK) mismatch, linkage cannot
close. Empty is white; only problems are saturated.

**Workspace panel.** A **settings card** on top: the voxel size, grid shape, orientation step, roll step
and tilt range the map was computed with (all saved in `result.json`'s `config.settings`). Edit one and
**Compute workspace** lights up while the old map hides; **Reset** goes back. *Colour by* workspace, IK
solutions, fraction of orientations or **consistency** (did FK of every IK answer land back on its target).
Heat maps use a perceptual colormap — viridis by default, or magma, plasma, inferno, cividis, and
**Reverse** — and consistency is a traffic light (green matched, amber some mismatched, red all). The
legend is a list: one row per bin with its swatch, label and count; untick a row to hide that bin (the
"nothing works" row starts hidden). The FK cloud explains itself next to its checkbox. *Selected point*
and *Ask here* state the angular resolution behind "N / M orientations".

**IK configurations panel.** One row per question (shoulder front/back, elbow up/down, wrist J5+/J5−),
two toggles each; every question keeps at least one answer (pressing the only lit one swaps to the
other). It filters the selected point's solution stepper (which names each solution's configuration),
the map, its counts and the joint-range histograms.

**Robot model.** For an arm with meshes: *Show mesh* visual / collision / both / none, *Opacity* and
*Show skeleton*. A pose whose code is a collision marks the parts in contact red (from the floor plane, when
one is set) and shows their collision mesh whatever Show says.

**Viewer extras.** Cut plane (look inside the shell), blob (voxel boundary surface: keeps holes and
separate bodies, unlike a convex hull), FK cloud, Jog sliders with the live code and torque, and
**Ask here**: a box you move *and tilt* in the 3-D view with the gizmo (or type its centre and roll /
pitch / yaw); its −Z is the approach (straight down when level); *Angles up to*, *Tilt step* and *Roll step*
set its orientation set, shown with the Python line that runs. **Compute box** samples it finer; **Drop
POI** checks every orientation at its centre and draws a green/grey spike per approach.

## Any URDF or RobotDescription, every kinematic chain

```python
from robot_reach.urdf import analyze_chains, arm_from_description, arm_from_urdf, chains

chains(desc)                                   # [(base, tip, dof), ...] — desc, URDF path or XML
arm = arm_from_description(desc, "ee_link")    # duck-typed: only calls desc.to_urdf_string()
results = analyze_chains(desc)                 # {"ee_link (6 DOF)": ReachResult, ...}
```

```bash
uv run --project /home/bam/robot_reach --extra viz python -m robot_reach urdf /abs/path/robot.urdf
```

FK comes from the URDF with stdlib XML + numpy (revolute, continuous, prismatic, mimic).
`arm_from_urdf(..., meshes=True)` (or `analyze_chains(..., arm_kw={"meshes": True})`) also reads every
link's visual and collision geometry (trimesh, the viz extra) into `Arm.meshes`, posed per q; links off
the chain (a gripper's fingers) ride along at their joint zero. Without an
analytic IK, a batched damped-least-squares IK runs from 8 seeds per target and merges duplicates,
so you still get several distinct branches (UR5e: 100 % solved, 4.5 branches on average; every one
matches a closed-form branch). It is slower than closed form — UR5e quick map (48 orientations,
131k targets) ~75 s vs ~19 s for the 132-orientation closed-form map — so pass `ik=` when you have
one. `quick=True` (default) samples 48 orientations at a grid step of extent/12.

## Find a good ready/rest pose for any arm

Where should an arm wait? `robot_reach.rest` measures one pose over a scene and the explorer shows
it: the arm in 3D, and beside it the three numbers that decide a rest pose.

```bash
uv run --project /home/bam/robot_reach --extra viz python -m robot_reach rest shoulder3
```

- **Footprint**: how far the hand reaches from a reference line (the belt's centre line, the
  shoulder's vertical) across and along, the hull area of the whole arm on the plane, and how far
  anything sticks past the arm's lane toward a neighbouring arm.
- **Clearance**: the lowest arm point over the region (the belt between its edges), measured along
  the plane's normal, and the clearance over each keep-out (a rail). Red only under the gate.
- **Holding power**: static gravity torque per joint by virtual work (tau = dU/dq through the arm's
  own FK, so a five-bar's closure is handled by its FK), into copper watts per motor
  (P = 3/2·R·i², i = |tau| / (kt·ratio)), or your measured `torque(q)` / `power(q, tau)`.

The template for your arm, in order (the shoulder3 example is `robot_reach.examples.rest_example`):

1. **The arm**: an `Arm` with masses (`mass_points` + `masses`) and, for real clearance, geometry:
   `meshes` + `mesh_poses` (CAD), or `rest.with_link_boxes(arm, width)` to fatten a skeleton.
2. **The scene** (arm frame, z up): `Scene(origin=<a point on the reference line>, across=, along=,
   plane_point=, plane_normal=, region_across=(lo, hi), keepouts=(KeepOut("rail", top=, across=),),
   neighbours=("along",), lane_along=(lo, hi), min_clearance=)`. Coordinates are measured from
   `origin`: across, along, up.
3. **The motors**: `Motor(kt, resistance, ratio)` per joint (`Motor.from_kv` for a Kv), or a
   measured `power(q, tau)`.
4. **Criteria before options**: `Gate`s (pass/fail) and anchored `Criterion`s (score 1 at `best`,
   0 at `worst`), fixed before you look at the candidates.
5. **The poses**: named poses from a robot_msgs named-poses JSON (`--poses`; name, description and
   digest shown) and candidates from any plain JSON (`--candidates`), then
   `rank(reports_for(study), study.gates, study.criteria)`.

```python
import numpy as np

from robot_reach.rest import Criterion, Gate, KeepOut, Motor, RestStudy, Scene, with_link_boxes
from robot_reach.robots import shoulder3

arm = with_link_boxes(shoulder3(), width=0.05, names=("base", "upper", "forearm"))
scene = Scene(origin=(0.0, 0.0, 0.0), plane_point=(0.35, 0.0, -0.05), region_across=(0.15, 0.55),
              keepouts=(KeepOut("far rail", top=0.0, across=(0.55, 0.58)),), lane_along=(-0.15, 0.15),
              min_clearance=0.10)
study = RestStudy(arm, scene, motors=(Motor(kt=0.10, resistance=0.25, ratio=15.0),) * arm.dof, hand=("forearm",),
                  gates=(Gate(">= 100 mm over the belt", "clearance_m", min=0.10),),
                  criteria=(Criterion("low holding power", "power_w", 2.0, best=0.0, worst=3.0),))
print(study.measure(np.deg2rad([0.0, 45.0, -90.0])).headline())
```

```text
{'footprint': '407 mm from the line · hull 0.022 m²', 'clearance': '168 mm', 'holding': '2.66 W'}
```

A candidates file is a list of rows (or `{"candidates": [...]}`, or `{name: row}`), each naming its
joints in radians (`q_rad`, `joint_rad`) or degrees (`q_deg`, `joint_deg`); a study's `aliases` map
other joint names (`J1`) to the arm's:

```json
{"candidates": [{"name": "fist up", "description": "claw up beside the forearm",
                 "joint_deg": {"J1": -2, "J2": 40, "C1": 70, "W1": 120, "W2": 90, "W3": 0}}]}
```

Viewer options (after the spec): `--pose NAME`, `--set JOINT=DEG` (a scripted jog), `--export DIR`
(one PNG + metrics JSON per pose and `index.json` with the ranking), `--out DIR` (where the
**Save PNG + card** button writes), `--no-view`, `--port`. The spec is an example name,
`/abs/file.py:func` or `module:func` returning a `RestStudy`.

### Pick IK debugger (`robot_reach.pick_viewer`)

Debug an arm's picks: a looked-at scene (point cloud, keep-out boxes, the belt), each object's top-ranked grasp as a clickable
claw section, and every IK solution of the one you click - the arm posed there, Prev / Next through them, every check with ✓ / ✗ and
a tooltip (what it tests, where its limit comes from), only the offending links red, an unreached branch still drawn (red) - beside a
reach map of where grasps are reachable at all. An opening slider, Re-solve, a drag gizmo that re-solves where you leave it.

Robot-agnostic like the rest-pose explorer: everything about the arm comes through a `PickSource` (`looks`, `load`, `solve`,
`retarget`, `reach`), which lives with the arm. bam_fb_v2's is bam_ws `src/dev/bam_rack_twin/bam_rack_twin/pick_ik.py`
(launcher `src/dev/bam_rack_twin/scripts/pick-ik-debugger`). `tests/test_pick_viewer.py` drives it with a fake source.

### Solve for the best pose of a use case

Zach's four cases (*"you have a robot arm ... define a workspace where you want to do picking and then
like zones that you need to stay clear of ... and then within that zone you can pick the ideal
position"*) are each a `PoseGoal` with a few settings, solved on any `Arm`:

```bash
uv run --project /home/bam/robot_reach --extra viz python -m robot_reach rest shoulder3 --solve
```

| Setting | What it says | Example (a belt) |
|---|---|---|
| `clearances` | least distance per scene zone (`"plane"` or its label, a keep-out's name, `"lane"`); `0` = touching allowed, `None` = ignored | 0.120 m while waste flows, ~0.020 m over an empty belt, 0 with the machine off |
| `torque` | `"held"` (energy = copper W) or `"limp"` (torque off: a passive rest that settles within `settle_deg` and survives a `kick_deg` nudge; energy 0) | `"limp"` when the machine is off |
| `workspace` | the task poses to be ready for (tool poses solved by the arm's IK or a numeric IK, or your planner's joint configurations); **readiness** = time to each (trapezoid per joint under `Arm.velocity_limits` / `acceleration_limits`, the slowest joint), mean and worst | hover points over the pick zone |
| `weights` | over `energy` (W), `readiness` (s), `compactness` (the hand's reach from the reference line), `occlusion` (fraction of the workspace a `Camera` loses behind the arm) | ready: readiness 3, energy 1 |

Gates first (clearances, limits less `stop_margin_deg`, closure, self-collision, torque limits when
held, the passive rest when limp, your own `Gate`s), then a weighted score over objectives normalised
over the poses that pass (or your `anchors`). `solve` samples the joint space (a closed chain through
its FK: a pose that does not close fails), refines the best few by a pattern search, and returns the
Pareto set, the pick and a NamedPose-ready `record` (a one-line description with the headline numbers,
a why listing the settings and the result; `goals.to_named_pose(record)`).

**Limp, what is modelled**: gradient flow on the potential of the arm's point masses through its own
FK (no inertia, so no overshoot); the joint limits are the hard stops; a joint holds while its gravity
torque is under `Arm.friction` (the pick also reports where it would end with no friction at all); a
zone the goal lets it touch holds the arm where it first touches — sliding about the contact is not
modelled.

In the explorer the **Use case** folder (its **Goal** dropdown) shows a goal's settings, the pick and its Pareto runners-up (the
**Solution** dropdown), the arm at the one chosen and a fourth headline number, readiness.
`--solve --solutions FILE` saves the solutions; `--solutions FILE` alone reloads them (a goal whose
settings changed is dropped and must be re-solved).

**bam_fb_v2** (the instance this was built for) lives in bam_ws, not here (robot_reach never imports
bam_ws): `docs/named_poses/rest_explorer/` — the full arm's CAD meshes and 15c masses, the measured
belt, the fitted J2/C1 comp, the description's named poses — launched with its `rest-explorer`
script. Its numbers match the 2026-11-20 W1-plumb study on all 11 of its poses within 2e-6 W and 1e-12 mm (test tolerance 0.01 W, 0.1 mm: `rest-explorer test`).

### A ready or rest pose by a weighted sum (`robot_reach.ready`)

The lighter, faster path: sample candidate poses once, measure a few metrics, and let a linear weighted sum
pick one — re-scored in well under a second whenever the weights or the item height change.

```bash
uv run --project /home/bam/robot_reach --extra viz python -m robot_reach ready ur5e_belt
```

```python
from robot_reach import ready as R
from robot_reach.examples import ready_example

arm, zone, camera = ready_example()                       # UR5e + 2F-85, a belt, an overhead camera
table = R.measure(arm, zone, camera, *R.candidates(arm, zone))   # slow, once (save with table.save)
best = R.pick(table, R.score(table, R.READY, item_height=0.10))  # fast: any weights, any item height
best.q, best.joint_deg(), best.values
```

Metrics (each a cost 0 best .. 1 worst): `readiness` (mean s to a hover over every belt point), `reach`
(mean distance to the item tops), `clearance` (gap over the tallest item), `occlusion` (belt the camera
loses), `torque` (static gravity torque, from the URDF's masses), `aim` (tool from straight down). Presets
`R.READY` and `R.REST`. The explorer: weights as sliders, the arm at the pick (or any rank), a heat map on the
belt, every item labelled with its distance and time, what the camera loses.

## Place any arm over a box workspace: robot placement

`robot_reach.placement` finds where to put an arm's base so it covers the most of a box (width × length × height,
placed in the world). The base pose is 6 numbers, world -> base (x, y, z, roll, pitch, yaw); each is fixed or free
within bounds. Coverage = the share of the box's sample points that fall in a grid voxel of the chosen workspace kind
(reachable ⊃ top down ⊃ hemisphere ⊃ dexterous), judged against the WORLD's straight down even when the base is
hung or tilted. Ties are broken by your pick: base highest, lowest, or most margin (share of all sampled
orientations reachable). Pure numpy over a saved reach result; nothing is re-solved.

```bash
uv run --project /home/bam/robot_reach --extra viz --with pycollada python -m robot_reach placement out/ur5e_urdf --box 0.6,0.4,0.2
```

```python
from robot_reach.placement import Param, ReachGrid, WorkBox, optimise
grid = ReachGrid.from_result(reach.load("out/ur5e_urdf"))
s = optimise(grid, WorkBox(size=(0.6, 0.4, 0.2), center=(0, 0, 0.1)), kind="top_down", secondary="highest",
             params={"x": Param.free(-1.2, 1.2), "y": Param.free(-1.2, 1.2), "z": Param.free(0.0, 1.2)})
s.best.describe(); s.options   # distinct options, best first
```

The viewer: the box (editable), per base param a slider + search toggle + bounds, **Optimise** with the ranked options
(click to apply), the workspace kind, the arm's own meshes at the base pose, and **slices** through the box: the normal
reach map on the plane, a red dot on every box point of that layer the arm does not cover, or **All slices** for
every gap in 3-D. Limits: nearest-voxel (as fine as the map); top down / hemisphere on a tilted base need a sampled
approach within 2° of the world's down, else they are judged as dexterous; the only collision notion is a keep-out
(the base never inside the box + 50 mm).

The planar mounting-height tool below is the 2-D special case for adapters that only produce a `PlaneMap`.

## Compare robots: finished analyses side by side

`robot_reach.compare` + its own viewer (`compare_viewer.py`, separate from the single-analysis viewer: the input is
finished analyses, nothing is recomputed). Every robot spawns at its normal base location (the origin) with a transform
gizmo on its base; ONE **Workspace** selector switches every robot's level together (reachable / top_down / hemisphere /
dexterous, judged against the world's down as in the placement view); each robot's level is a see-through **shell** in
its own colour, traced around its voxels (never a convex hull: on the UR5e's hemisphere a hull over-claims +29 % volume);
a **section plane** cuts the shells away and draws each robot's outline on it; a draggable **work box** gives a robots ×
levels table of the % of the box each robot covers from where its base is now.

```bash
uv run --project /home/bam/robot_reach --extra viz python -m robot_reach compare out/ur3e out/ur5e out/ur10e
uv run --project /home/bam/robot_reach python -m robot_reach compare out/ur3e out/ur5e out/ur10e --box 0.6,0.4,0.2 --centre 0.45,0,0.1 --no-view
```

```python
cmp = reach.compare(["out/ur3e", "out/ur5e", "out/ur10e"])       # folders or loaded results
cmp.set_level("hemisphere")                                       # lock step: one level for every robot
cmp.set_pose("ur10e", (1.2, 0, 0, 0, 0, 0))                       # x, y, z (m), roll, pitch, yaw (rad)
cmp.volumes()                                                     # {name: m³} on each robot's own grid
cmp.box_coverage(reach.Box(center=(0.45, 0, 0.1), size=(0.6, 0.4, 0.2)))["ur5e"]   # {level: fraction}
cmp.display()                                                     # the viewer
from robot_reach.plots import outline_atlas
outline_atlas(cmp).savefig("atlas.png")                           # static: levels as columns, top + side + volume
```

| Lock step: one dropdown, every robot | A base dragged by its gizmo | The work box and its coverage table |
|---|---|---|
| ![](docs/media/compare/hemisphere.png) | ![](docs/media/compare/gizmo-dragged.png) | ![](docs/media/compare/box-coverage.png) |

Limit, stated in the viewer: robots on different grids (or grids out of phase, or a base moved off the shared lattice)
are compared by snapping each world point to the robot's nearest voxel, so an outline's edge can move by up to half
that robot's voxel; the panel gives each robot's measured worst snap (0 = exact). Volumes and shells are exact to each
robot's own grid. Point sets will remove the snap later.

## Mount a planar arm over a belt: the mounting height

`robot_reach.mounting` picks how high to mount an arm over a conveyor so the whole belt is reachable and far
from singularities (Zach, 2026-12-01: edge-of-belt picks failed with the five-bar near a singularity). The
seam is a `PlaneMap`: the arm's cross-belt plane sampled once (reachable or not, plus margin layers in [0, 1],
0 = singular), written by the arm's own adapter or by `plane_map_from_arm(arm, across, up, hanging=True)`.
Then, for a belt `width` wide centred at `centre` (default: the middle of the arm's widest reachable run),
every depth is scored on TCP targets across the belt and up to the item height: coverage, the widest belt
fully covered, and the worst / mean margin over the reachable targets. Best = most coverage, then the
largest worst margin. Distance along the belt does not enter.

```bash
uv run --project /home/bam/robot_reach --extra viz python -m robot_reach mounting --demo
```

BAM's bam_fb_v2 map comes from bam_ws `docs/robot_mounting_height/bam_fb_v2_map.py` (its own IK and admit rule).

## Drawing into someone else's scene

```python
from robot_reach.overlay import add_reach_map

overlay = add_reach_map(server, result.reach, parent_frame="/facility/robot_1")
overlay.kind = "four_dof"      # reachable | four_dof (top-down) | hemisphere | dexterous
overlay.update(color_by="IK solutions", colormap="magma", hidden={"0"})   # legend bins: overlay.bins
overlay.visible = False
```

Imports nothing from viser and uses only calls present in viser 1.0.16 and 1.1.1.

## Examples (measured 2026-11-23, one process, `taskset -c 2-5,16,17` on a loaded host)

The gallery's first run computes every arm before the viewer opens: **~1 min** for all seven (was
2 min 46 s on the same cores before the coarse gallery grid and the shape-fitted grid). Recompute any arm
finer from its settings card.

| Arm | DOF | IK solutions | Grid (shape) | Time |
|---|---|---|---|---|
| pendulum | 1 | 1 | — (workspace is a circle: FK cloud) | 0.5 s |
| rr | 2 | 2 | 1,266 points (hull; box 1,476) | 0.5 s |
| five_bar | 2 | 4 | 1,142 points (hull) | 0.5 s |
| shoulder3 | 3 | 4 | 3,847 points (hull; box 5,776) | 1.2 s |
| ur5e | 6 | 8 | 1,420 points (hull; box 2,197) × 132 orientations | 13–21 s |
| ur5e (URDF), numeric IK | 6 | up to 8 | 685 points (hull; box 1,000) × 48 orientations | ~21 s |
| ur5e + 2F-85 (URDF), TCP | 6 | up to 8 | 682 points (hull; box 1,000) × 48 orientations | ~22 s |

## What v2 kept from bam_reach v1 (bam_ws, July 2026)

| Element | v1 `bam_reach` | v2 `robot_reach` | Must survive |
|---|---|---|---|
| FK/IK in as functions | `Kinematics` protocol, `FunctionalKinematics` | `Arm(fk=, ik=)`, batched | any solver plugs in |
| Validity rule | IK ∧ FK ∧ round trip ∧ no checked collision | same, plus limits, torque, singular | unchecked ≠ free |
| Workspaces | four masks over one map | same, as levels 3-6 | one IK run |
| Lower-DOF arms | position-only targets | `task="position"` | no false 6-DOF claim |
| Grid | centred, expand never shrink, FK-bounded | same | authored box never clipped |
| Storage | versioned npz, no pickle | same | readable without the code |
| v1 field names | `joint_names`, `joint_solutions`, `valid_mask`, `reach_scores` | same names | robot_trajectories duck-types them |
| IK branches | first one only | **all of them** | click through solutions |
| Speed | one Python call per pose | vectorised, chunked | — |
| Joint space | none | slice / sweep / line / range bars | — |

v1 still owns the workcell studio, the dog-leg campaign and the trajectory dataset; they move here
only when needed.

## Tests

```bash
uv run --project /home/bam/robot_reach --extra test pytest -q
```
