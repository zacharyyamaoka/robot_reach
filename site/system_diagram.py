"""The landing page's "How it fits together": the types (boxes) and the functions between them (arrows), drawn as an
inline SVG block diagram and written out as Python pseudo-code, both rendered from the ONE spec below.

Every name in the spec is a dotted path into the real package (or robot_msgs). `check()` resolves each one at build
time and checks what it can against the code: the name exists, a function's return annotation names the box its
arrow points at, and every `keyword=` in the pseudo-code is a parameter of that function. site/build_site.py refuses
to build on a failure, and tests/test_site_diagram.py runs the same check, so the picture cannot drift from the code.

WHY a spec and not a call graph traced from the source (Zach, 2026-12-06: "draw the system diagram that shows the types
and the functions"): which calls are the API, and which are internals, is a design statement; the spec states it, the
check keeps it true. WHY the edges are only the ones the code has (no "PoseSamples -> placement" arrow): placement reads
the saved reach map (`ReachGrid.from_result`) and the ready pose starts from the robot itself (`ready.ready_poses`);
drawing a link the code does not make would be inventing one.
"""

from __future__ import annotations

import ast
import html
import importlib
import inspect
import textwrap
from dataclasses import dataclass, field


# ============================================================================================== spec types
@dataclass(frozen=True)
class Node:
    """A box: a type (or a value on disk / a robot_msgs message / something outside the package)."""

    id: str
    label: str  # shown in the box; for a type it is the class name, checked against `ref`
    ref: str | None  # dotted path to the class; None: outside the package (`sub` says what it is)
    sub: str = ""  # second line: what it holds
    kind: str = "type"  # type | msg (robot_msgs) | data (a folder, arrays) | outside
    annot: str | None = None  # the pseudo-code annotation (default: label); "" = the call returns nothing kept
    var: str = ""  # the pseudo-code variable


@dataclass(frozen=True)
class Edge:
    """An arrow: the function (or method, or property) that turns `src` into `dst`."""

    src: str
    dst: str
    call: str  # the label on the arrow
    ref: str  # dotted path to the function / method / property
    code: str  # the pseudo-code right-hand side
    note: str = ""  # the pseudo-code comment
    also: tuple[str, ...] = ()  # other names the call or note uses, checked too
    side: str | None = None  # a node drawn beside the arrow, feeding it (an input that is not the chain's)


@dataclass(frozen=True)
class Given:
    """An input the pseudo-code builds before a lane's calls (a zone, a goal), checked like an edge."""

    var: str
    annot: str
    code: str
    ref: str
    note: str = ""
    at: int = 0  # emitted just before the lane's step `at` (analyze() makes its orientations right before IK)


@dataclass(frozen=True)
class Lane:
    """A chain of arrows. `anchor`: the node it branches from (None: the lane starts the diagram)."""

    title: str
    anchor: str | None
    steps: tuple[Edge, ...]
    given: tuple[Given, ...] = ()
    inline: bool = False  # drawn on in the first lane's column (its anchor is that lane's last box), not as a branch


@dataclass(frozen=True)
class Diagram:
    name: str
    nodes: tuple[Node, ...]
    lanes: tuple[Lane, ...]
    preamble: str = ""  # pseudo-code before the first lane
    indent: str = ""  # every lane's pseudo-code indented by this (a function body)
    width: int = 118  # pseudo-code line length the notes are fitted to
    node_map: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self):
        self.node_map.update({n.id: n for n in self.nodes})


# ============================================================================================== the spec
# The outer API: what a user calls. Names are the code's; `import robot_reach as reach` (Zach, 2026-12-06: "INstead of
# calling it rr, which is similar to like rerun ... lets call it import robot_reach as reach").
OUTER = Diagram(
    name="outer",
    preamble=("import numpy as np\n\nimport robot_reach as reach\nfrom robot_reach import goals, placement, points, ready, rest, urdf\n"
              ),
    nodes=(
        Node("robot", "RobotDescription", None, "or a .urdf, or your own fk, ik: anything with to_urdf_string()", "outside",
             annot="RobotDescription", var="description"),
        Node("arm", "Arm", "robot_reach.arm.Arm", "batched fk(q) · ik(T) → every IK solution, a Code each", var="arm"),
        Node("result", "ReachResult", "robot_reach.analyze.ReachResult", "reach: ReachMap · joint_maps · ranges · FK cloud",
             var="result"),
        Node("folder", "result folder", None, "result.json + *.reach.npz + cloud.npz, no pickle", "data", annot="Path",
             var="folder"),
        Node("loaded", "ReachResult", "robot_reach.analyze.ReachResult", "the arm rebuilt from its recorded factory",
             var="result"),
        Node("viewer", "viser viewer", None, "click a point, step its IK solutions, recompute live", "outside", annot=""),
        Node("ws", "ReachableWorkspace", "robot_reach.workspace.ReachableWorkspace",
             "named, nested regions over every checked IK solution", var="ws"),
        Node("region", "WorkspaceRegion", "robot_reach.workspace.WorkspaceRegion",
             "narrowed by .inside(zone) · .only(elbow=) · .within(deg)", var="region"),
        Node("samples", "PoseSamples", "robot_reach.workspace.PoseSamples", "pose (n, 4, 4) · q (n, dof) · configuration",
             var="picks"),
        Node("msgs", "Pose · JointState", "robot_msgs.geometry.Pose", "robot_msgs, one per sample", "msg",
             annot="list[Pose]", var="poses"),
        Node("pointset", "PositionSet", "robot_reach.points.PositionSet", "named positions; every orientation asked at each",
             annot="list[PositionSet]", var="sets"),
        Node("setresult", "ReachResult", "robot_reach.analyze.ReachResult", "+ one ReachMap per named set: result.points[name]",
             var="result"),
        Node("moresets", "ReachResult", "robot_reach.analyze.ReachResult", "a NEW result with one more set; the old one untouched",
             var="more"),
        Node("setws", "ReachableWorkspace", "robot_reach.workspace.ReachableWorkspace", "any named set as the sampling API",
             var="belt_ws"),
        Node("grid", "ReachGrid", "robot_reach.placement.ReachGrid", "the saved reach map as a voxel lookup", var="grid"),
        Node("search", "Search", "robot_reach.placement.Search", "every refined option, ranked by coverage", var="search"),
        Node("placement", "Placement", "robot_reach.placement.Placement", "base pose · coverage of the box · describe()",
             var="base"),
        Node("named", "NamedPoses", "robot_msgs.manipulation.NamedPose", "robot_msgs, one per use case: ready, rest",
             "msg", annot="dict[str, NamedPose]", var="named"),
        Node("study", "RestStudy", "robot_reach.rest.RestStudy", "an arm over a Scene, with how to price a hold", var="study"),
        Node("solution", "Solution", "robot_reach.goals.Solution", "gates passed · Pareto set · the pick", var="solution"),
        Node("record", "record", None, "a NamedPose-ready dict: joints, digest, why", "data", annot="dict", var="rec"),
        Node("named2", "NamedPose", "robot_msgs.manipulation.NamedPose", "robot_msgs, digest-stamped", "msg", var="pose"),
    ),
    lanes=(
        Lane("Kinematics in", None, (
            Edge("robot", "arm", "urdf.arm_from_description(description, tip)", "robot_reach.urdf.arm_from_description",
                 'urdf.arm_from_description(description, "tool0")', "or urdf.arm_from_urdf(path, tip), Arm(fk=, ik=), ur5e()",
                 also=("robot_reach.urdf.arm_from_urdf", "robot_reach.robots.ur5e")),
            Edge("arm", "result", "analyze(arm, config)", "robot_reach.analyze.analyze", "reach.analyze(arm, config)",
                 "FK cloud → fitted grid → IK everywhere → re-check → levels (one level in); config recorded",
                 also=("robot_reach.analyze.ReachResult.reach_config",)),
        ), given=(
            Given("config", "ReachConfig", "reach.ReachConfig(step=(0.05, 0.05, 0.05), n_fk=20_000)", "robot_reach.config.ReachConfig",
                  "voxel step per axis, grid shape, joint maps, orientation recipe; ReachConfig() = the defaults", at=1),
        )),
        Lane("Store and view", "result", (
            Edge("result", "folder", ".save(folder)", "robot_reach.analyze.ReachResult.save", 'result.save("out/ur5e")',
                 "plain arrays + JSON, readable without the code"),
            Edge("folder", "loaded", "load(folder)", "robot_reach.analyze.load", "reach.load(folder)",
                 "any time later, in any process"),
            Edge("loaded", "viewer", ".display()", "robot_reach.analyze.ReachResult.display", "result.display()",
                 "blocks; Python recomputes as you click"),
        )),
        Lane("Sample targets", "result", (
            Edge("result", "ws", ".workspace()", "robot_reach.analyze.ReachResult.workspace", "result.workspace()"),
            Edge("ws", "region", ".top_down · .regions[name]", "robot_reach.workspace.ReachableWorkspace.top_down",
                 'ws.top_down.inside(belt).only(elbow="up")', "reachable ⊃ top_down ⊃ hemisphere ⊃ dexterous, + your own",
                 also=("robot_reach.workspace.ReachableWorkspace.regions", "robot_reach.workspace.WorkspaceRegion.inside",
                       "robot_reach.workspace.WorkspaceRegion.only", "robot_reach.workspace.WorkspaceRegion.within")),
            Edge("region", "samples", ".sample(n, rng)", "robot_reach.workspace.WorkspaceRegion.sample",
                 "region.sample(3, np.random.default_rng(0))", "or .sample_pairs(n, rng), .sample_waypoints(n, k, rng)",
                 also=("robot_reach.workspace.WorkspaceRegion.sample_pairs", "robot_reach.workspace.WorkspaceRegion.sample_waypoints")),
            Edge("samples", "msgs", ".poses() · .joint_states()", "robot_reach.workspace.PoseSamples.poses", "picks.poses()",
                 "and picks.joint_states() -> list[JointState]",
                 also=("robot_reach.workspace.PoseSamples.joint_states", "robot_msgs.sensor.JointState")),
        ), given=(
            Given("belt", "Box", "reach.Box(center=(0.45, 0.0, 0.05), size=(0.30, 0.40, 0.10))", "robot_reach.sampling.Box",
                  "any zone with contains(points): Box, Cylinder"),
        )),
        Lane("Named position sets", "arm", (
            Edge("arm", "setresult", "analyze(arm, positions=, orientations=)", "robot_reach.analyze.analyze",
                 "reach.analyze(arm, positions=sets, orientations=orientations)",
                 "every orientation at every position of every set; saved as sets/<name>.reach.npz",
                 also=("robot_reach.analyze.ReachResult.points", "robot_reach.points.point", "robot_reach.points.bubble",
                       "robot_reach.points.from_interests", "robot_reach.points.from_named_poses"),
                 side="pointset"),
            Edge("setresult", "moresets", ".with_points(set)", "robot_reach.analyze.ReachResult.with_points",
                 'result.with_points(points.point("drop_bin", (0.30, -0.45, 0.30)))', "add_points is its alias",
                 also=("robot_reach.analyze.ReachResult.add_points",)),
            Edge("moresets", "setws", '.workspace("belt")', "robot_reach.analyze.ReachResult.workspace", 'more.workspace("belt")',
                 "the belt's own voxel; .top_down.sample(n, rng) as above"),
        ), given=(
            Given("sets", "list[PositionSet]", '[points.lattice("belt", belt, step=0.025), points.point("drop_bin", (0.30, -0.45, 0.30))]',
                  "robot_reach.points.lattice", "generators: lattice, point, bubble, from_interests, from_named_poses"),
            Given("orientations", "OrientationSet", "reach.OrientationSet.sample(down=(0.0, 0.0, -1.0))",
                  "robot_reach.orientations.OrientationSet.sample", "one set for every position; a new set = a new analysis"),
        )),
        Lane("Place the base", "result", (
            Edge("result", "grid", "ReachGrid.from_result(result)", "robot_reach.placement.ReachGrid.from_result",
                 "placement.ReachGrid.from_result(result)", "nothing re-solved"),
            Edge("grid", "search", "optimise(grid, box, params=, kind=)", "robot_reach.placement.optimise",
                 'placement.optimise(grid, box, params=free, kind="top_down")', "searches the free base numbers",
                 also=("robot_reach.placement.Param.free",)),
            Edge("search", "placement", ".best", "robot_reach.placement.Search", "search.best", "then base.describe()",
                 also=("robot_reach.placement.Placement.describe",)),
        ), given=(
            Given("box", "WorkBox", "placement.WorkBox(size=(0.60, 0.40, 0.20), center=(0.0, 0.0, 0.10))",
                  "robot_reach.placement.WorkBox", "the belt, bin or table to cover"),
            Given("free", "dict[str, Param]", '{"x": placement.Param.free(-1.2, 1.2), "z": placement.Param.free(-0.8, 1.2)}',
                  "robot_reach.placement.Param.free", "the rest fixed at 0"),
        )),
        Lane("Rest by gates", "arm", (
            Edge("arm", "study", "RestStudy(arm, scene)", "robot_reach.rest.RestStudy", "rest.RestStudy(arm, scene)",
                 "footprint, clearance, holding power", also=("robot_reach.rest.Scene",)),
            Edge("study", "solution", "goals.solve(study, goal)", "robot_reach.goals.solve", "goals.solve(study, goal)",
                 "gates first, then the Pareto set, then the pick", also=("robot_reach.goals.PoseGoal",)),
            Edge("solution", "record", "goals.record(study, solution)", "robot_reach.goals.record",
                 "goals.record(study, solution)"),
            Edge("record", "named2", "goals.to_named_pose(rec)", "robot_reach.goals.to_named_pose", "goals.to_named_pose(rec)"),
        ), given=(
            Given("scene", "rest.Scene", "rest.Scene(origin=(0.55, 0.0, -0.10))", "robot_reach.rest.Scene", "where the arm rests"),
            Given("goal", "goals.PoseGoal", 'goals.PoseGoal("rest", torque="held")', "robot_reach.goals.PoseGoal",
                  "clearances, held / limp, weights"),
        )),
        Lane("Ready poses", "robot", (
            Edge("robot", "named", "ready.ready_poses(description, zone, camera=)", "robot_reach.ready.ready_poses",
                 "ready.ready_poses(description, zone, camera=camera)",
                 "candidates measured once (PoseTable), scored per use case by weights",
                 also=("robot_reach.ready.PoseTable", "robot_reach.ready.PRESETS")),
        ), given=(
            Given("zone", "ready.Workspace", "ready.Workspace(centre=(0.55, 0.0, -0.10), length=0.70, width=0.40)",
                  "robot_reach.ready.Workspace", "where the items pass"),
            Given("camera", "goals.Camera", "goals.Camera((0.55, 0.0, 0.75), look=(0.0, 0.0, -1.0))", "robot_reach.goals.Camera",
                  "the overhead camera, for occlusion"),
        )),
    ),
)

# One level in: what analyze() runs (analyze.py), in its order, with its own names.
INNER = Diagram(
    name="inner",
    preamble="def analyze(arm: Arm, config: ReachConfig) -> ReachResult:",
    indent="    ",
    width=66,
    nodes=(
        Node("arm", "Arm", "robot_reach.arm.Arm", "your FK + IK", var="arm"),
        Node("cloud", "FKCloud", "robot_reach.sampling.FKCloud", "random joints → tool poses, a Code each", var="cloud"),
        Node("positions", "grid positions", None, "(P, 3) m, inside the tightest box / sphere / cylinder / hull", "data",
             annot="np.ndarray", var="positions"),
        Node("orientations", "OrientationSet", "robot_reach.orientations.OrientationSet", "22 approaches × 6 rolls",
             var="orientations"),
        Node("map", "ReachMap", "robot_reach.reach.ReachMap", "code (P, O, S) · every OK solution · .levels()", var="reach"),
        Node("joint_maps", "JointMap", "robot_reach.joint_space.JointMap", "joint-pair slice + sweep, why each fails",
             annot="list[JointMap]", var="joint_maps"),
        Node("ranges", "JointRanges", "robot_reach.joint_space.JointRanges", "limits vs the angles OK solutions use",
             var="ranges"),
        Node("result", "ReachResult", "robot_reach.analyze.ReachResult", "what .save() writes", annot=""),
    ),
    lanes=(
        Lane("1. FK cloud -> 2. reach map", None, (
            Edge("arm", "cloud", "fk_cloud(arm, config.n_fk)", "robot_reach.sampling.fk_cloud", "fk_cloud(arm, config.n_fk)",
                 "bounds the grid: nobody guesses an extent"),
            Edge("cloud", "positions", "fit_grid(cloud.points, config.step)", "robot_reach.sampling.fit_grid",
                 "fit_grid(cloud.points, config.step)[0]", "the lattice (a step per axis) kept inside the tightest fitted shape",
                 also=("robot_reach.sampling.FKCloud.points",)),
            Edge("positions", "map", "reach_map(arm, positions, orientations)", "robot_reach.reach.reach_map",
                 "reach_map(arm, positions, orientations)",
                 "checked_inverse(arm, T) at every target: every IK solution kept, then re-checked: "
                 "joint limits, FK round trip, duplicates, collision, torque, singular",
                 also=("robot_reach.arm.Arm.inverse", "robot_reach.arm.Arm.forward_codes", "robot_reach.reach.ReachMap.levels",
                       "robot_reach.reach.checked_inverse"),
                 side="orientations"),
        ), given=(
            Given("orientations", "OrientationSet", "config.orientation.build()", "robot_reach.config.OrientationConfig.build",
                  "one set, shared by every grid point; its down direction fixes top-down", at=2),
        )),
        Lane("3. joint maps", "arm", (
            Edge("arm", "joint_maps", "joint_map(arm, axes, mode)", "robot_reach.joint_space.joint_map",
                 '[joint_map(arm, axes, mode=m) for axes in config.joint_axes for m in ("slice", "sweep")]',
                 "per joint pair; a 1-DOF arm gets a line with its torque"),
        )),
        Lane("4. joint ranges", "map", (
            Edge("map", "ranges", "joint_ranges(arm, reach)", "robot_reach.joint_space.joint_ranges", "joint_ranges(arm, reach)",
                 "limits vs the range the working solutions use"),
        )),
        Lane("the result", "map", (
            Edge("map", "result", "ReachResult(reach=, joint_maps=, ranges=, …)", "robot_reach.analyze.ReachResult",
                 "return ReachResult(reach=reach, joint_maps=joint_maps, ranges=ranges, cloud_q=cloud.q, ...)"),
        ), inline=True),
    ),
)

DIAGRAMS = (OUTER, INNER)


# ============================================================================================== check against the code
def resolve(ref: str):
    """'pkg.mod.Class.attr' -> the object: the longest importable module prefix, then attributes (a property stays one)."""
    parts = ref.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            obj = inspect.getattr_static(obj, name) if inspect.isclass(obj) else getattr(obj, name)
        return obj
    raise ImportError(ref)


def _callable_of(obj):
    if isinstance(obj, property):
        return obj.fget
    if isinstance(obj, (classmethod, staticmethod)):
        return obj.__func__
    return obj


def _base(annotation: str) -> str:
    """'dict[str, NamedPose]' -> 'dict'; 'robot_reach.arm.Arm' -> 'Arm'; "'Search'" -> 'Search'."""
    return annotation.strip("'\" ").split("[")[0].split(".")[-1].split("|")[0].strip()


def check(diagrams=DIAGRAMS) -> list[str]:
    """Every problem found, as a sentence; [] when the spec matches the code."""
    problems = []
    for d in diagrams:
        for n in d.nodes:
            if n.ref is None:
                continue
            try:
                obj = resolve(n.ref)
            except (ImportError, AttributeError) as e:
                problems.append(f"{d.name}: node {n.id}: {n.ref} does not exist ({e})")
                continue
            if n.kind == "type" and getattr(obj, "__name__", None) != n.label:
                problems.append(f"{d.name}: node {n.id} says {n.label!r} but {n.ref} is {getattr(obj, '__name__', obj)!r}")
        for lane in d.lanes:
            if lane.anchor is not None and lane.anchor not in d.node_map:
                problems.append(f"{d.name}: lane {lane.title!r} anchors on unknown node {lane.anchor!r}")
            prev = lane.anchor
            for i, e in enumerate(lane.steps):
                for end in (e.src, e.dst) + ((e.side,) if e.side else ()):
                    if end not in d.node_map:
                        problems.append(f"{d.name}: edge {e.call!r} names unknown node {end!r}")
                if i and e.src != prev or (i == 0 and lane.anchor is not None and e.src != lane.anchor):
                    problems.append(f"{d.name}: lane {lane.title!r} is not a chain at {e.call!r}")
                prev = e.dst
                problems += _check_call(d, e.ref, e.code, e.also, f"{d.name}: {e.call!r}", d.node_map.get(e.dst))
            for g in lane.given:
                problems += _check_call(d, g.ref, g.code, (), f"{d.name}: given {g.var}", None)
    return problems


def _check_call(d: Diagram, ref: str, code: str, also, where: str, dst: Node | None) -> list[str]:
    out = []
    for r in (ref, *also):
        try:
            resolve(r)
        except (ImportError, AttributeError) as e:
            out.append(f"{where}: {r} does not exist ({e})")
    try:
        obj = _callable_of(resolve(ref))
    except (ImportError, AttributeError):
        return out
    name = ref.split(".")[-1]
    # the return annotation names the box the arrow points at (a constructor: the class is the box)
    if dst is not None and dst.ref is not None:
        if inspect.isclass(obj):
            if not (dst.ref == ref or _base(dst.label) == obj.__name__ or (dst.ref.split(".")[-1] == obj.__name__)):
                # `.best` on Search: an attribute of the class, typed in its annotations
                hint = getattr(obj, "__annotations__", {})
                want = _base(dst.annot or dst.label)
                if not any(_base(str(v)) == want for v in hint.values()):
                    out.append(f"{where}: {obj.__name__} does not make a {dst.label}")
        else:
            ret = inspect.signature(obj).return_annotation if callable(obj) else inspect.Signature.empty
            if ret is not inspect.Signature.empty:
                want = {_base(dst.annot or dst.label), dst.ref.split(".")[-1], "Self"}
                if _base(str(ret)) not in want:
                    out.append(f"{where}: {ref} returns {ret!r}, the diagram says {dst.annot or dst.label}")
    # every keyword the pseudo-code passes is a parameter
    target = obj.__init__ if inspect.isclass(obj) else obj
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return out
    open_kw = any(p.kind is p.VAR_KEYWORD for p in params.values())
    try:
        tree = ast.parse(code.replace(", ...)", ")").replace("...", "None"))
    except SyntaxError as e:
        return out + [f"{where}: pseudo-code does not parse ({e})"]
    for call in ast.walk(tree):
        if isinstance(call, ast.Call):
            fn = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
            if fn == name and not open_kw:
                for kw in call.keywords:
                    if kw.arg and kw.arg not in params:
                        out.append(f"{where}: {ref} has no parameter {kw.arg!r}")
    return out


# ============================================================================================== pseudo-code
def pseudo_code(d: Diagram, max_width: int | None = None) -> str:
    """The diagram top to bottom as Python: one line per arrow, `var: Type = call  # note` (a long note goes above)."""
    max_width = max_width or d.width
    out = [d.preamble.rstrip("\n")] if d.preamble else []
    seen = set()
    for lane in d.lanes:
        rows: list[tuple[str, str]] = []

        def given(at):
            rows.extend((f"{g.var}: {g.annot} = {g.code}", g.note) for g in lane.given if g.at == at)

        n0 = d.node_map[lane.steps[0].src]
        if lane.anchor is None and n0.ref is None and n0.id not in seen:  # an input from outside: name its type
            rows.append((f"{n0.var}: {n0.annot or n0.label}", n0.sub))
        for i, e in enumerate(lane.steps):
            given(i)
            n = d.node_map[e.dst]
            annot = n.label if n.annot is None else n.annot
            rows.append((f"{n.var}: {annot} = {e.code}" if annot else e.code, e.note))
            seen.add(e.dst)
        given(len(lane.steps))
        ind = d.indent
        # the notes line up in one column, placed where the most of them fit beside their code; the rest go above
        noted = [r for r in rows if r[1]]

        def fit(col):
            return [r for r in noted if len(r[0]) <= col and len(ind) + col + 4 + len(r[1]) <= max_width]

        col = max(sorted({len(c) for c, _ in noted}), key=lambda k: len(fit(k)), default=0)
        beside = fit(col)
        out += ["", f"{ind}# {lane.title}"] if not d.indent or out[-1:] != [d.preamble] else [f"{ind}# {lane.title}"]
        for c, note in rows:
            if not note:
                out.append(ind + c)
            elif any(r[0] is c for r in beside):
                out.append(f"{ind}{c:<{col}}  # {note}")
            else:  # too long for one line: the note goes above, wrapped
                out += [f"{ind}# {w}" for w in textwrap.wrap(note, max_width - len(ind) - 2)]
                out.append(ind + c)
    return "\n".join(out).lstrip("\n") + "\n"


# ============================================================================================== SVG
KIND_CLASS = {"type": "sd-type", "msg": "sd-msg", "data": "sd-data", "outside": "sd-out"}


def _wrap(text: str, width: int) -> list[str]:
    """Wrap at argument and word boundaries ("fn(" / "a, " / " · " / spaces); a single token longer than the line is
    kept whole (never cut inside a name: truthful rendering), the caller sizes the box for it."""
    if len(text) <= width:
        return [text]
    marked = text.replace("(", "(\u0000").replace(" ", " \u0000")  # every token keeps its trailing space
    out, cur = [], ""
    for tok in marked.split("\u0000"):
        if cur and len((cur + tok).rstrip()) > width:
            out.append(cur.rstrip())
            cur = tok
        else:
            cur += tok
    if cur.strip():
        out.append(cur.rstrip())
    return out


@dataclass
class _Geom:
    col_w: float
    node_w: float
    node_h: float
    pitch: float  # row to row
    pad: float
    label_chars: int
    sub_chars: int
    title_px: float = 14.0
    sub_px: float = 11.0
    edge_px: float = 11.5


def _layout_columns(d: Diagram):
    """Desktop: each lane is a column; a branching lane starts one row under its anchor, joined by a bus from it."""
    pos = {}  # node id -> (col, row)
    lane_col = []
    col = 0
    first = d.lanes[0]
    nodes0 = [first.steps[0].src] + [e.dst for e in first.steps]
    for r, nid in enumerate(nodes0):
        pos[nid] = (0, r)
    lane_col.append(0)
    for lane in d.lanes[1:]:
        ar = pos[lane.anchor][1]
        if lane.inline:
            c = 0
        else:
            col += 1
            c = col
        for r, e in enumerate(lane.steps):
            pos[e.dst] = (c, ar + 1 + r)
        lane_col.append(c)
    return pos, lane_col


def _layout_stack(d: Diagram):
    """Phone: one column; every lane after the first restarts under a 'from <anchor>' tag."""
    pos, lane_row = {}, [0.0]
    first = d.lanes[0]
    chain = [first.steps[0].src] + [e.dst for e in first.steps]
    for r, nid in enumerate(chain):
        pos[nid] = (0, float(r))
    last = len(chain) - 1.0
    for lane in d.lanes[1:]:
        tag = last + 1.0  # the lane's "FROM <anchor>" tag sits where the next box would
        lane_row.append(tag)
        r = tag + 0.85
        for e in lane.steps:
            pos[e.dst] = (0, r)
            r += 1.0
        last = r - 1.0
    return pos, lane_row


def svg(d: Diagram, mode: str = "wide") -> str:
    """The block diagram as inline SVG, coloured by the page's own tokens (so it follows light / dark)."""
    if mode == "wide":
        g = _Geom(col_w=190, node_w=176, node_h=58, pitch=136, pad=8, label_chars=22, sub_chars=27)
        pos, lane_col = _layout_columns(d)
    else:
        g = _Geom(col_w=360, node_w=300, node_h=56, pitch=128, pad=30, label_chars=38, sub_chars=42, title_px=15, sub_px=12,
                  edge_px=12.5)
        pos, lane_row = _layout_stack(d)
    side_nodes = {e.side for lane in d.lanes for e in lane.steps if e.side}
    # every box as tall as the one with the most subtitle lines: nothing is cut off
    lines = max(len(_wrap(n.sub, g.sub_chars)) for n in d.nodes)
    grow = max(0.0, 30 + lines * (g.sub_px + 2) + 4 - g.node_h)
    g.node_h += grow
    g.pitch += grow

    def xy(nid):
        c, r = pos[nid]
        return g.pad + c * g.col_w, 16 + r * g.pitch

    if mode == "wide":  # a side input sits one column right of its arrow's source box (or in a new column)
        free_col = max(c for c, _ in pos.values()) + 1
        for lane in d.lanes:
            for e in lane.steps:
                if e.side:
                    c, r = pos[e.src]
                    used = {cc for (cc, rr) in pos.values() if rr == r}
                    pos[e.side] = (c + 1 if c + 1 not in used else free_col, r)
    width = (max(c for c, _ in pos.values()) + 1) * g.col_w + 2 * g.pad - (g.col_w - g.node_w)
    if mode != "wide":
        width = 360
    height = 16 + (max(r for _, r in pos.values())) * g.pitch + g.node_h + 20
    parts = []

    def node(nid, w=None, h=None, x=None, y=None, small=False):
        n = d.node_map[nid]
        x0, y0 = xy(nid) if x is None else (x, y)
        w = w or g.node_w
        h = h or g.node_h
        cls = KIND_CLASS[n.kind]
        tip = html.escape(n.ref or n.sub)
        tpx = g.title_px - (2 if small else 0)
        subs = _wrap(n.sub, int(g.sub_chars * w / g.node_w))
        out = [f'<g class="sd-node {cls}"><title>{tip}</title>',
               f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8"/>',
               f'<text class="sd-t" x="{x0 + 10:.1f}" y="{y0 + 20:.1f}" font-size="{tpx}">{html.escape(n.label)}</text>']
        for i, s in enumerate(subs):
            out.append(f'<text class="sd-s" x="{x0 + 10:.1f}" y="{y0 + 36 + i * (g.sub_px + 2):.1f}" font-size="{g.sub_px}">'
                       f"{html.escape(s)}</text>")
        out.append("</g>")
        return "".join(out)

    def label(x, y_top, y_bot, text, chars=None):
        lines = _wrap(text, chars or g.label_chars)
        lh = g.edge_px + 3
        y = (y_top + y_bot) / 2 - (len(lines) - 1) * lh / 2 + g.edge_px * 0.35
        return "".join(f'<text class="sd-e" x="{x:.1f}" y="{y + i * lh:.1f}" font-size="{g.edge_px}">{html.escape(s)}</text>'
                       for i, s in enumerate(lines))

    def arrow(x1, y1, x2, y2, pts=()):
        path = " ".join(f"L{px:.1f},{py:.1f}" for px, py in pts)
        return f'<path class="sd-a" d="M{x1:.1f},{y1:.1f} {path} L{x2:.1f},{y2:.1f}" marker-end="url(#sd-arrow-{d.name}-{mode})"/>'

    drawn = set()
    for li, lane in enumerate(d.lanes):
        for si, e in enumerate(lane.steps):
            sx, sy = xy(e.src)
            dx, dy = xy(e.dst)
            ax = dx + 18  # the arrow runs down the column's left side; its label sits right of it
            if mode == "wide" and si == 0 and lane.anchor is not None and not lane.inline:
                # bus: out of the anchor's right side, across, then down into the lane's first box
                by = sy + g.node_h / 2
                parts.append(arrow(sx + g.node_w, by, ax, dy - 2, [(ax, by)]))
                parts.append(label(ax + 9, by + 6, dy - 4, e.call))
            elif mode != "wide" and si == 0 and lane.anchor is not None:
                ty = 16 + lane_row[li] * g.pitch
                anchor_label = d.node_map[lane.anchor].label
                parts.append(f'<text class="sd-lane" x="{g.pad:.1f}" y="{ty + 4:.1f}" font-size="12.5">'
                             f'{html.escape(lane.title.upper())} · from {html.escape(anchor_label)}</text>')
                parts.append(arrow(ax, ty + 14, ax, dy - 2))
                parts.append(label(ax + 9, ty + 14, dy - 4, e.call))
            else:
                parts.append(arrow(ax, sy + g.node_h, ax, dy - 2))
                narrow_side = e.side is not None and mode != "wide"
                parts.append(label(ax + 9, sy + g.node_h + 4, dy - 4, e.call, chars=20 if narrow_side else None))
            if e.side:
                if mode == "wide":  # down out of the side box, into the target box's right side
                    ox, oy = xy(e.side)
                    mx = ox + g.node_w / 2
                    tx = dx + g.node_w - 24  # into the target's top, right of the arrow's label
                    parts.append(arrow(mx, oy + g.node_h, tx, dy - 2, [(mx, dy - 12), (tx, dy - 12)]))
                    parts.append(node(e.side))
                else:  # phone: a small box in the arrow's gap, right of its label
                    w2 = 132
                    h2 = 30 + len(_wrap(d.node_map[e.side].sub, int(g.sub_chars * w2 / g.node_w))) * (g.sub_px + 2)
                    x2 = 352 - w2
                    y2 = sy + g.node_h + (dy - sy - g.node_h - h2) / 2
                    parts.append(node(e.side, w=w2, h=h2, x=x2, y=y2, small=True))
                    parts.append(arrow(x2, y2 + h2 / 2, ax + 3, y2 + h2 / 2))
                drawn.add(e.side)
    for nid in pos:
        if nid not in drawn and nid not in side_nodes:
            parts.append(node(nid))
    marker = (f'<defs><marker id="sd-arrow-{d.name}-{mode}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
              f'orient="auto-start-reverse"><path class="sd-ah" d="M0,0 L10,5 L0,10 z"/></marker></defs>')
    title = "How robot_reach fits together" if d.name == "outer" else "What analyze() does"
    return (f'<svg class="sd sd-{mode}" viewBox="0 0 {width:.0f} {height:.0f}" width="{width:.0f}" role="img" '
            f'aria-label="{html.escape(title)}: types as boxes, functions as arrows">{marker}{"".join(parts)}</svg>')


CSS = """
.sd-wrap{margin:0 0 16px;padding:16px;border:var(--pt-border-w) solid var(--pt-line);border-radius:var(--pt-radius);background:var(--pt-bg);overflow:hidden}
.sd{display:block;width:100%;height:auto;max-width:100%}
.sd .sd-node rect{fill:var(--pt-bg);stroke:var(--pt-brand);stroke-width:1.4}
.sd .sd-msg rect{fill:var(--pt-accent-soft);stroke:var(--pt-accent)}
.sd .sd-data rect{fill:var(--pt-bg-soft);stroke:var(--pt-text-3);stroke-dasharray:5 4}
.sd .sd-out rect{fill:var(--pt-bg-soft);stroke:var(--pt-line);stroke-width:1.6}
.sd .sd-t{fill:var(--pt-text);font-family:var(--pt-font-display);font-weight:700}
.sd .sd-s{fill:var(--pt-text-2);font-family:var(--pt-font-base)}
.sd .sd-e{fill:var(--c-fn);font-family:var(--pt-font-mono)}
.sd .sd-lane{fill:var(--pt-accent);font-family:var(--pt-font-base);font-weight:700;letter-spacing:.06em}
.sd .sd-a{fill:none;stroke:var(--pt-text-3);stroke-width:1.4}
.sd .sd-ah{fill:var(--pt-text-3)}
.sd-narrow{display:none;max-width:420px;margin:0 auto}
.sd-key{display:flex;flex-wrap:wrap;gap:6px 16px;margin:0 0 12px;font-size:13px;color:var(--pt-text-2)}
.sd-key i{display:inline-block;width:14px;height:11px;border-radius:3px;margin-right:6px;vertical-align:-1px;border:1.4px solid var(--pt-brand);background:var(--pt-bg)}
.sd-key .k-msg i{border-color:var(--pt-accent);background:var(--pt-accent-soft)}
.sd-key .k-data i{border:1.4px dashed var(--pt-text-3);background:var(--pt-bg-soft)}
.sd-key .k-out i{border-color:var(--pt-line);background:var(--pt-bg-soft)}
.sd-key code{font-size:12.5px;color:var(--c-fn)}
.sd-h{font-family:var(--pt-font-display);font-size:19px;margin:8px 0 8px;letter-spacing:-.01em}
.sd-cols{display:grid;grid-template-columns:minmax(0,604px) minmax(0,1fr);gap:20px;align-items:start}
.sd-cols h3{font-family:var(--pt-font-display);font-size:19px;margin:0 0 6px;letter-spacing:-.01em}
.sd-cols p{margin:0 0 12px;color:var(--pt-text-2);font-size:14px;line-height:1.55}
.sd-cols .code pre{font-size:12.5px;line-height:1.65}
@media (max-width:900px){.sd-wide{display:none}.sd-narrow{display:block}.sd-cols{grid-template-columns:minmax(0,1fr)}}
"""


def key_html() -> str:
    return ('<p class="sd-key"><span><i></i>a robot_reach type</span><span class="k-msg"><i></i>a robot_msgs message</span>'
            '<span class="k-data"><i></i>arrays / files</span><span class="k-out"><i></i>outside the package</span>'
            '<span><code>fn(args)</code> on an arrow: the call that makes the next box</span></p>')


def figure_html(d: Diagram) -> str:
    return f'<div class="sd-wrap">{svg(d, "wide")}{svg(d, "narrow")}</div>'


if __name__ == "__main__":
    bad = check()
    print("\n".join(bad) if bad else "diagram spec matches the code")
    print(pseudo_code(OUTER))
    print(pseudo_code(INNER))
