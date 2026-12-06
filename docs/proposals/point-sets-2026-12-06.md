# Proposal: named point sets — generators make points, one analysis checks them all

- **Status:** proposal, not merged into `src/`. Prototype: [`point_sets.py`](point_sets.py) (runs on `main` today).
- **Date:** 2026-12-06 · **Author:** Claude (Opus 5.5) for Zach
- **Ask:** `~/zach_brain/Sources/Daily Notes/Daily Note - Dec 6 2026.md`, section "Whats next here"
- **Diagram:** [`point-sets-2026-12-06.svg`](point-sets-2026-12-06.svg)

![generators → PointSet → reach_map → result / viewer / downstream](point-sets-2026-12-06.svg)

## Summary

1. **A point set is the one unit: named positions × one orientation set.** A point is one position with the
   shared orientation set. A pose is one position with only its own orientation. A region is not data: it is a
   generator that makes a lattice at its own step. The bubble is the same kind of generator (FK cloud → fitted
   shape → lattice).
2. **The engine already exists.** `rr.reach_map(arm, positions, orientations)` *is* `add_points`. The viewer's
   *Compute box* and *Drop POI* already call it. They throw the answer away on the next click. What's missing is
   a name, a saved file and a show/hide switch, not new solving code.
3. **Recommendation (option B):** `PointSet` data, generator functions, and
   `reach.analyze(arm, points=[...])` returns a result holding one `ReachMap` per named set. Each set is saved as
   `sets/<name>.reach.npz` and is a `ReachableWorkspace` on demand. Named things are read from where they
   already live: `NamedPose` in robot_msgs, and `PointOfInterest` / `RegionOfInterest` in
   `bam_robot_descriptions`. No new named type.

Measured on the UR5e (output pasted under *Proof*): the dense 25 mm belt run and the 106 mm bubble
**disagree on 269 of 5,049 belt points**. The bubble over-claims 67 points as top-down and misses 202.
That's the error `placement.py`'s nearest-voxel coverage carries today.

---

## 1. Challenging the brief

The note bakes in a few assumptions. Each one, and what I'd keep or change:

| Assumption in the note | Steelman of the other view | Call |
|---|---|---|
| Points, poses and regions are **three kinds** of thing (`named_positions / named_poses / named_regions`) | They are one thing at three sizes. Every reach question is *(positions) × (orientation set)*: a point is P=1 × the shared set, a pose is P=1 × O=1, and a region is P=many × the shared set. A *task space region* (Berenson et al. 2011) unifies them the same way: a pose plus bounds. | **One type, `PointSet`.** Three generators make it. |
| A pose needs **separate handling** ("we want to test that exact orientation not something else") | True for the orientation, not for the machinery. A one-orientation `OrientationSet` already goes through `reach_map` unchanged, with codes, branches and configurations. | Same engine. A pose set simply has no *levels*: levels need an orientation **set**. Its answer is OK / code / IK solutions / configurations. |
| A **region** is a named thing you store | A region is a *recipe* (box + step + orientation set). The stored thing is the lattice it produced, plus the recipe as provenance. Storing only the recipe means re-solving to look, which breaks compute-once/view-later. Storing only points loses *why* they are there. | Region = **generator**. The saved set keeps `source = {generator: "lattice", box, step}`. |
| Named things live **in the robot description** | Split by owner. *Robot-intrinsic* names (home, ready) are already `robot_msgs.manipulation.NamedPose`, published by a description. *Cell* names (belt, drop bin, camera target) are not the robot's. They already exist as `bam_robot_descriptions` `PointOfInterest` / `RegionOfInterest` on `RobotDescription.interests`, written by `scene_authoring.to_interest_description()`. Its docstring already says "Reach-analysis inputs use world-resolved poses". | **Don't invent `named_regions`.** robot_reach gets duck-typed readers (`from_interests`, `from_named_poses`), the same way `arm_from_description` only calls `to_urdf_string()`. The analysis owns only the realised sets. |
| "Solve them all **batched together**" | `reach_map` already chunks at 20k targets, so one big batch saves almost nothing. Sets with different orientation sets can't share a (P, O, S) array anyway. | Solve **per set**. Batching stays an implementation detail. |
| Points from many sources **merge** into one cloud | v1 did exactly that: *FR – ROI and POI position sources compose without duplicates*, a union with duplicates collapsed. That's simpler for one solve. | **Reversed on purpose:** show/hide and per-set numbers need the names, so sets stay separate. A point in two sets is two questions, which is fine. |
| The default analysis should become configurable now that it's "just a generator" | Your 11-23 rule: "the entire point is to do a full workspace analysis. All you get to set is the resolution." | **Kept.** `bubble()` takes only resolution. Custom shapes are *other* sets. |
| "Technically I could do this outside with an IK call" | See §1a. | Partly true. The library earns its place only through the re-checks and the named, saved, comparable sets. |

### 1a. "Why not just call IK outside?" — the honest answer

A 1×1 `reach_map` **is** the IK call outside, plus everything robot_reach exists for:

- **No lazy-solver over-claim.** Every IK "OK" is re-checked for joint limits (trying the ±2π twin), the FK round
  trip, duplicate branches, your FK/IK collision codes, gravity torque and singularity. A bare `ik(T)` returns
  whatever the solver says.
- **Every branch, named.** You get all S solutions, each tagged with its IK configuration
  (shoulder × elbow × wrist), not "a solution". In the run below, `pick_center` has all 8.
- **A reason when it fails.** `too_far` gives `NO_SOLUTION ×8`. Elsewhere you get `JOINT_LIMIT`, `SINGULAR`,
  `SELF_COLLISION` and so on, in the same vocabulary and colours as the bubble.
- **Levels need a set.** "Top-down at every yaw here?" is 6 orientations, and "dexterous" is 132. That's a
  `point()`, not one IK call.
- **It compounds.** The question you'd really ask again and again is "*the belt*, on every arm / every
  placement". A named, saved set means `bam_fb_v2` and the UR5e answer the *same* `belt` and the viewer shows
  both. A one-off script answers once.

Where it adds **little**: a single yes/no inside another program that already trusts its IK and needs no record.
Call `arm.inverse(T)` there. The proposal doesn't stop that.

## 2. Prior art (brief)

| Work | What it does | What we take / skip |
|---|---|---|
| Zacharias, Borst & Hirzinger, *Capturing robot workspace structure: representing robot capabilities*, IROS 2007 | **Capability map**: voxels × directions on a sphere per voxel; a reachability index = fraction reachable | Our levels and `reach_scores` are this. One shared orientation set per voxel = their sphere. |
| Porges, Stouraitis, Borst & Roa, *Reachability and capability analysis for manipulation tasks*, ROBOT 2013 | Compares how to sample positions/orientations for those maps; resolution matters | Why a region deserves its own finer lattice, rather than nearest-voxel lookups. |
| Diankov, *Automated Construction of Robotic Manipulation Programs* (CMU PhD, 2010); OpenRAVE `kinematicreachability` + `inversereachability` | A precomputed 6-D reachability database, inverted for base placement | Same split as ours (map once, query later). Placement-by-inversion matches `placement.py`. |
| Vahrenkamp, Asfour & Dillmann, *Robot placement based on reachability inversion*, ICRA 2013 (Simox) | Inverse reachability for base placement | `placement.py` lineage. A dense region set makes its coverage exact instead of voxel-quantised. |
| Makhal & Goins, *Reuleaux: robot base placement by reachability analysis*, IEEE IRC 2018 (ROS) | Reachability map of spheres × poses; inverse map; base placement | Same as above, in ROS. Map only, with no named task sets. |
| ROS-Industrial **REACH** (github.com/ros-industrial/reach, ROSCon 2019) | Plugins: `TargetPoseGenerator` → `IKSolver` → `Evaluator` (a score per solution) → `Display`, `Logger`. Targets are poses in the kinematic base frame. Results are serialised and reloadable | **The closest prior art to this proposal.** It already splits "where do targets come from" from "solve and score". We keep that split. We differ in shipping one shared orientation set (fair levels) and every branch with a code, where REACH has one solution and a fitness score. |
| Berenson, Srinivasa & Kuffner, *Task Space Regions*, IJRR 2011 | A target = pose + 6-D bounds; samples it | The theory behind "point / pose / region are one thing". Skipped as the storage form because levels need a discrete shared set. A later `from_space(...)` generator could sample a TSR, or a robot_msgs `Space(Pose with Value ranges)`, which is the same idea in your vocabulary. |
| Drake / pinocchio / cuRobo users | Call `InverseKinematics` / batched IK per target in user code | The "IK outside" path. Fast (cuRobo on GPU) but with no shared re-checks, levels or saved map. |
| MoveIt | No reachability map in core. People use Reuleaux or REACH, or try IK per pose | The 2025 pain this package started from ("planning into unreachable points"). |

(Citations are from memory except REACH, whose plugin names were checked on its GitHub README on 2026-12-06.)

## 3. Criteria first

| # | Criterion | Weight | Why it matters for you |
|---|---|---|---|
| C1 | **Truth:** every answer is checked like the bubble (same re-checks, codes, branches) | 25 | The package's thesis ("never trust a solver's OK") |
| C2 | **Generator-agnostic:** `add_points` doesn't care what made the points | 20 | Your converged ask |
| C3 | **Composes with what exists:** `ReachMap`, `ReachableWorkspace` + regions registry, viewer, robot_msgs; no duplicate type | 20 | Stable sub-assembly; "never invent a duplicate type" |
| C4 | **Fair comparison:** the same orientation set and levels across sets by default; resolution recorded when not | 15 | "we check the same orientations at all the points so we can make fair comparisons" |
| C5 | **Reads top to bottom:** a declarative recipe, new objects returned, domain names | 10 | Your readable-Python rule |
| C6 | **Change size / risk:** files touched, schema bump, back-compat | 10 | Other agents are in the repo; the `Arm` contract is a barrier |

## 4. Options

All three keep `reach_map` as the one engine and differ in where the sets live.

### A. Mutating convenience on the result: `result.add_points(name, ...)`

```python
import robot_reach as reach
from robot_reach.robots import ur5e

result = reach.analyze(ur5e())                                   # the bubble, as today
result.add_points("belt", reach.Box((0.7, 0, 0), (0.4, 0.8, 0.2)).grid(0.025))
result.add_pose("pick_center", tool_pose)                        # one exact orientation
result.add_points("drop_bin", [(0.30, -0.45, 0.30)])             # every shared orientation
result.save("out/ur5e")                                          # sets/ next to reach.reach.npz
reach.load("out/ur5e").display()                                 # Point sets panel: one row per name
```

- **+** Closest to your words, and the smallest diff.
- **−** It mutates a result (after `save`, which version is on disk?). There are two verbs (`add_points` vs
  `add_pose`) for one concept. Provenance is an afterthought (a bare array has no `source`). It needs a live arm
  on the result, which a loaded result may not have.

### B. Point sets as data; generators are functions; `analyze` runs the recipe (**recommended**)

```python
import robot_reach as reach
from robot_reach import points                       # the generators: each returns a PointSet
from robot_reach.robots import ur5e

arm = ur5e()
belt = reach.Box(center=(0.70, 0.0, 0.0), size=(0.4, 0.8, 0.2))

recipe = [
    points.bubble(arm),                                               # FK cloud -> fitted shape -> lattice (today's analyze)
    points.lattice("belt", belt, step=0.025),                         # a region: re-analysed densely, not looked up
    points.point("drop_bin", (0.30, -0.45, 0.30)),                    # every orientation of the shared set
    points.pose("pick_center", tool_pose),                            # only its own orientation
    *points.from_named_poses(named_poses, arm),                      # robot_msgs NamedPose (joint ones via FK)
    *points.from_interests(cell_description, base_from_world),        # POI -> point(), ROI -> lattice()
]
result = reach.analyze(arm, points=recipe)            # one ReachMap per set; the bubble is just recipe[0]
result.save("out/ur5e")

more = result.with_points(points.lattice("belt_fine", belt, step=0.010))   # a NEW result; the old one untouched
more.points["belt"].levels()                          # the ReachMap you know
more.workspace("belt").top_down.only(elbow="up").sample_pairs(100, rng)    # ReachableWorkspace, unchanged code
reach.load("out/ur5e").display()                      # Point sets panel: one row per set, show/hide each
```

```python
@dataclass(frozen=True)
class PointSet:
    name: str
    positions: np.ndarray                  # (P, 3) arm base frame, m
    orientations: OrientationSet | None    # None = the result's shared set (fair levels)
    source: dict                           # {"generator": "lattice", "box": ..., "step_m": ...} — provenance only
```

- **+** It matches your split exactly: generators → points → one analysis. A set is previewable *before* solving
  (draw the lattice, count the targets, estimate seconds from the bubble's rate: the viewer already does this
  for the settings card). Results are values, not mutated (your "APIs return new objects" rule). `from_interests`
  / `from_named_poses` read the types that already exist.
- **−** It's one new module (`points.py`) and a `ReachResult` schema bump (v4). `analyze()`'s signature grows by
  one keyword.

### C. One flat target table

Every target is a row `(set, position, orientation)`. There's one solve over all rows, and a set is an index mask.

```python
targets = reach.targets.concat([bubble_targets, belt_targets, pick_pose_target])  # (N, 4, 4) + set_id (N,)
table = reach.solve(arm, targets)                    # code (N, S), sol_q, sol_config
table.where(set="belt").levels(shared)               # levels re-derived from rows
```

- **+** Any mix of per-target orientations (K poses, K different orientations, one set). It's the most general,
  and one solve.
- **−** It breaks the (P, O, S) shape that `ReachMap`, `ReachableWorkspace`, `placement.ReachGrid`, the viewer and
  saved v1–v3 results are all built on. Levels must be rebuilt from rows. That's a barrier refactor for little
  gain, since batching across sets buys nothing (§1).

### Scores (0–5)

| Criterion (weight) | A | **B** | C |
|---|---|---|---|
| C1 truth (25) | 5 | 5 | 5 |
| C2 generator-agnostic (20) | 3 | 5 | 5 |
| C3 composes (20) | 4 | 5 | 2 |
| C4 fair comparison (15) | 4 | 5 | 4 |
| C5 reads top to bottom (10) | 3 | 5 | 3 |
| C6 change size / risk (10) | 5 | 4 | 1 |
| **Weighted /100** | **81** | **98** | **73** |

## 5. The recommendation in detail (B)

**Result schema `robot_reach.result.v4`.**

```text
out/ur5e/
  result.json          "point_sets": [{name, source, orientation: resolution(), shared_orientations, summary}, ...]
  reach.reach.npz      the bubble, kept at this path (v1–v3 readers keep working); also listed as set "bubble"
  sets/<name>.reach.npz  one ReachMap per other set: the existing reach_map.v2 file, unchanged
  cloud.npz, joint_maps.npz   unchanged
```

A v1–v3 result loads with one set, `bubble`. A pose set is a ReachMap with P=1, O=1. Its `summary` has no levels.

**Viewer.**

- A *Point sets* panel lists one row per set: checkbox, name, `N pts · step`, and the headline (top-down % for
  a lattice; "8 IK solutions" or the failure code for a pose).
- Each set is drawn at its **own** voxel size. A pose is drawn as a tool triad coloured OK/failed. A point is
  drawn as today's POI hedgehog.
- Clicking any point in any visible set opens the same *Selected point* stepper (orientation × IK solution).
- *Ask here → Compute box / Drop POI* adds a set named `box 1`, `poi 1` and so on instead of replacing
  `layer_reach`. *Save sets* writes them.
- The legend counts follow the visible sets.

**Composition.**

- `result.workspace(name="bubble")` builds `ReachableWorkspace.from_reach_map(result.points[name], voxel_size=step)`.
  Regions, `inside`, `only`, `within` and `sample_pairs` all work unchanged (proved below on `belt`).
- `ws.regions.register` stays per workspace.
- `placement.ReachGrid` can later take a dense set instead of nearest-voxel lookups. That's a follow-up, not
  part of this proposal.

**Named things.** robot_reach never imports `bam_robot_descriptions`:

- `from_interests(desc, base_from_world)` reads `desc.interests` duck-typed:
  - a `PointOfInterest` becomes `point(name, xyz)`, or `pose(...)` if you want its rpy honoured (open question 2);
  - a `RegionOfInterest` becomes `lattice(name, box(xyz, rpy, size), step)`.
- Frames are explicit: interests are in the world, sets are in the arm base, and you pass the transform (v1's
  "re-express before combining" rule).
- `from_named_poses` reads `robot_msgs.manipulation.NamedPose`:
  - a cartesian one becomes `pose(name, tool_pose)`;
  - a joint one becomes `pose(name, FK(q))`, so the re-checks still apply.

**What changes in `src/` when it lands** (the barrier analysis):

- a new `points.py` (generators + `PointSet`);
- `analyze(points=)`, plus `ReachResult.points` / `with_points` / `workspace(name)`, and the v4 save/load;
- the viewer's Ask-here layers become sets.

The `Arm` contract is untouched. `reach_map` is untouched, apart from accepting a one-orientation set, which
already works. One wart to fix in passing: robot_reach has three box types (`sampling.Box` axis-aligned,
`placement.WorkBox` yawed, and the viewer's rotated `box_positions`). `lattice` should take one box with a
pose: robot_msgs `SolidPrimitive.box` + a pose, which is what `RegionOfInterest` already is.

## 6. Proof: the prototype runs today

```bash
taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach python /home/bam/robot_reach/docs/proposals/point_sets.py
```

Real output (2026-12-06, closed-form UR5e, `src/` as on `main` @ 3bf9d11):

```text
UR5e (closed form), shared orientation set: approach -z: tilt 0…180° from it in 45° rings (22 directions) × roll 0…300° every 60° (6 rolls) = 132 orientations
solved 6 sets in 59.8 s

[bubble] 4,224 points @ 106 mm × 132 orientations = 557,568 targets, 21.22 s
    share of points at least: {'reachable': 0.747, 'top-down': 0.601, 'hemisphere': 0.334, 'dexterous': 0.301}
[belt] 5,049 points @ 25 mm × 132 orientations = 666,468 targets, 38.42 s
    share of points at least: {'reachable': 0.977, 'top-down': 0.943, 'hemisphere': 0.465, 'dexterous': 0.465}
[drop_bin] 1 points × 132 orientations = 132 targets, 0.0 s
    share of points at least: {'reachable': 1.0, 'top-down': 1.0, 'hemisphere': 1.0, 'dexterous': 1.0}
[pick_center] REACHABLE: 8 IK solutions · codes {'OK': 8} · shoulder back · elbow up · wrist J5+, shoulder back · elbow down · wrist J5+, shoulder back · elbow up · wrist J5−, shoulder back · elbow down · wrist J5−, shoulder front · elbow down · wrist J5+, shoulder front · elbow up · wrist J5+, shoulder front · elbow down · wrist J5−, shoulder front · elbow up · wrist J5−
[camera_peek] REACHABLE: 8 IK solutions · codes {'OK': 8} · shoulder back · elbow up · wrist J5+, shoulder back · elbow down · wrist J5+, shoulder back · elbow up · wrist J5−, shoulder back · elbow down · wrist J5−, shoulder front · elbow down · wrist J5+, shoulder front · elbow up · wrist J5+, shoulder front · elbow down · wrist J5−, shoulder front · elbow up · wrist J5−
[too_far] NOT reachable: 0 IK solutions · codes {'NO_SOLUTION': 8}

belt, top-down at every yaw — coarse bubble (nearest voxel) vs dense re-analysis:
    coarse voxel 106 mm says 91.6% of the belt's 5,049 points;  dense 25 mm analysis finds 94.3%
    they disagree on 269 of the belt's points (5.3%): 67 the bubble over-claims, 202 it misses

result.workspace('belt').top_down.only(elbow='up').sample_pairs(3) -> pose (3, 2, 4, 4), q (3, 2, 6)
    first pair's IK configuration: shoulder back · elbow up · wrist J5+

saved /home/bam/robot_reach/out/point_sets_ur5e: ['point_sets.json', 'sets/belt.reach.npz', 'sets/bubble.reach.npz', 'sets/camera_peek.reach.npz', 'sets/drop_bin.reach.npz', 'sets/pick_center.reach.npz', 'sets/too_far.reach.npz']
```

What this shows:

- **Not either/or, measured.** The belt sits at the edge of reach. There the coarse bubble's nearest-voxel answer
  is wrong on 5.3 % of the belt, in **both** directions (67 over-claims, 202 misses). Only a dense re-analysis
  removes the over-claim.
- **Same engine, same truth.** Exact poses get all 8 configurations or a reason (`NO_SOLUTION`). A point gets its
  levels over the same 132 orientations as the bubble.
- **Composes unchanged.** The dense `belt` set is a `ReachableWorkspace` with `.top_down.only(elbow="up")` and
  `sample_pairs`, with no new code.
- **Saves as existing files.** Each set is an ordinary `*.reach.npz` and the index is one JSON.

Not done here: the viewer panel (no viewer change in this proposal), `from_interests` / `from_named_poses`
(described, not prototyped: the cell's descriptions live in bam_ws's own venv), and bam_fb_v2.

## 7. Open questions only you can answer (each with the default I'd take)

1. **K poses with K different orientations as ONE set** (e.g. 12 pick poses along the belt, each its own yaw)?
   *Default: no.* One set per named pose, grouped by a name prefix (`pick/01`…). That's how `NamedPose` is
   named anyway, and it keeps (P, O, S). If you want K-in-one, a set gains a "paired" layout (O=1 per point).
2. **A `PointOfInterest` has rpy.** Is it a point (all orientations) or a pose (that orientation)?
   *Default: a point.* POIs are drawn as spheres, so the rpy reads as frame placement, not a tool orientation.
   Pass `as_pose=True` to honour it.
3. **Should a dense region also get a finer orientation set**, or always the shared one? *Default: the shared one*
   (fair levels). An override is allowed, its resolution is recorded per set, and the panel says
   "levels over 132 vs 486 orientations" when they differ.
4. **The name of the verb.** You wrote `add_points`. B makes `analyze(arm, points=[...])` + `result.with_points(...)`
   (new objects). *Default: B's names, with `add_points` kept as a one-line alias* if you want your word in the
   API.
5. **Land it?** *Default: when you say go*, as one lane:
   - `points.py`;
   - `analyze(points=)` and result v4;
   - viewer *Point sets* panel;
   - Ask-here → sets;
   - tests.

   The tests: the bubble generator reproduces today's `analyze` grid bit for bit, a v3 result loads as one set,
   and a pose set's codes match a direct `reach_map`. This touches the viewer, so it waits for the mesh-performance
   lane to land. It also has to enter the API-freeze PEP *before* the freeze ([stable-subassembly-2026-12-06.md](stable-subassembly-2026-12-06.md) §1): the
   names `PointSet`, `points.*`, `analyze(points=)` and `result.v4` are what that PEP would freeze.
