"""Map robot_reach's internal layout from the source itself (stdlib ast only, no import of the package).

    python3 docs/proposals/api_layout/layout_scan.py          # writes docs/proposals/api_layout/out/{layout.json, imports.dot, imports.svg}

What it measures, per module of src/robot_reach:

- layer (assigned below, by what the module is FOR; the one hand-kept table in this file),
- lines, internal imports (eager at module top vs lazy inside a function), external imports,
- per top-level function and method: a purity verdict from the AST
    pure          numpy in -> numpy out: no I/O, no clock, no threads, no viser/matplotlib, no global writes,
                  no unseeded randomness, and calls no user callables it was handed (no `arm.` / `self.arm`)
    pure-given-arm  the same, except it calls the arm's FK/IK (pure only if those are)
    impure        anything else (reason recorded: the first offending name)
- duplicated helpers: functions whose names say they do the same job (rpy -> matrix, Fibonacci directions, ...).

WHY ast, not pydeps: pydeps would import the package (viser, trimesh, robot_msgs) to find edges, and it cannot
see lazy imports inside functions, which is exactly where this package hides its viewer/consumer coupling.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src" / "robot_reach"
OUT = Path(__file__).resolve().parent / "out"

LAYERS = {
    # the contract every other layer speaks
    "arm": "contract", "codes": "contract", "configurations": "contract",
    # where points and orientations come from today
    "orientations": "generators", "sampling": "generators", "blobs": "generators",
    # the one engine and its result
    "reach": "engine", "joint_space": "engine", "analyze": "engine",
    # downstream sampling API over a result
    "workspace": "results",
    # arms in: URDF reader and the built-in arms
    "urdf": "arms", "robots": "arms", "robots.planar": "arms", "robots.spatial": "arms",
    "robots.five_bar_pan": "arms", "robots.five_bar_pan_cpp": "arms", "robots.five_bar_pan_hook": "arms",
    # drawing
    "viewer": "viewers", "overlay": "viewers", "plots": "viewers",
    # consumers: they USE a reach answer (or an arm) for one task
    "placement": "consumers", "placement_viewer": "consumers", "mounting": "consumers", "mounting_viewer": "consumers",
    "ready": "consumers", "ready_viewer": "consumers", "rest": "consumers", "rest_viewer": "consumers",
    "rest_plots": "consumers", "goals": "consumers", "pick_viewer": "consumers", "camera_view": "consumers",
    # entry points
    "__main__": "cli", "examples": "cli", "__init__": "cli",
}
LAYER_COLORS = {
    "contract": "#e8eef8", "generators": "#d9f2e3", "engine": "#fde9c8", "results": "#fff6cc", "arms": "#eee6f7",
    "viewers": "#f2f2f2", "consumers": "#fbdada", "cli": "#ffffff",
}
LAYER_ORDER = ["generators", "contract", "engine", "results", "arms", "viewers", "consumers", "cli"]

IMPURE_NAMES = {
    "open", "print", "input", "exec", "eval", "write_text", "read_text", "write_bytes", "read_bytes", "mkdir", "unlink",
    "savez", "savez_compressed", "save", "load", "savefig", "perf_counter", "time", "sleep", "Thread", "Lock", "RLock",
    "subprocess", "run", "Popen", "add_gui_slider", "add_gui_button", "add_point_cloud", "add_mesh_simple", "scene", "gui",
    "random", "default_rng", "import_module", "spec_from_file_location", "exec_module",
}
IMPURE_MODULES = {"json", "time", "threading", "subprocess", "os", "shutil", "tempfile", "ctypes", "importlib", "viser",
                  "matplotlib", "trimesh", "pathlib", "html", "argparse", "traceback", "sys", "hashlib"}
ARM_CALLS = {"forward", "inverse", "forward_codes", "check", "jacobian", "manipulability", "gravity_torque", "surface",
             "collision_codes", "is_singular", "fk", "ik", "skeleton", "mass_points", "mesh_poses"}

DUPLICATE_GROUPS = {
    "roll/pitch/yaw -> rotation matrix (robot_msgs.geometry.rotations.euler_to_matrix exists)":
        ["viewer.rpy_matrix", "placement.rpy_matrices", "urdf.rpy_matrix"],
    "rotation matrix -> roll/pitch/yaw (robot_msgs: matrix_to_euler)": ["viewer.matrix_rpy"],
    "quaternion -> rotation matrix (robot_msgs: quat_to_matrix)": ["viewer.wxyz_matrix"],
    "rotation matrix -> wxyz quaternion (all three already call robot_msgs)": ["viewer._wxyz", "rest_viewer._wxyz", "pick_viewer._wxyz"],
    "Fibonacci sphere directions (graspnet generate_views)": ["sampling._sphere_directions", "placement._sphere_directions"],
    "frame from one axis (v1 get_rotation_matrix_from_z, grasping _plane_basis)":
        ["orientations._frame_from_z", "ready.Workspace.axes"],
    "tool straight down at a yaw (a 1-ring orientation set)": ["ready.tool_down", "examples/point_sets.top_down_pose"],
    "box lattice in its own frame, then posed": ["sampling.Box.grid", "viewer.box_positions", "placement.WorkBox.local_points",
                                                 "ready.Workspace.points"],
    "rotation about one axis": ["orientations._rot_z", "robots.five_bar_pan.rx", "robots.five_bar_pan.ry", "urdf._rotations",
                                "robots.five_bar_pan.rodrigues"],
    "wrap joints into limits (+-2pi twin)": ["reach._wrap_into_limits", "urdf.into_limits", "rest.wrap_into_limits"],
    "a 'workspace' box type": ["sampling.Box", "placement.WorkBox", "ready.Workspace", "goals.Workspace", "mounting.Belt"],
}


def module_name(path: Path) -> str:
    rel = path.relative_to(SRC).with_suffix("")
    return ".".join(rel.parts)


def resolve(current: str, node: ast.ImportFrom) -> str | None:
    """A relative import -> the robot_reach module it names (None for an external one)."""
    if node.level == 0:
        if node.module and node.module.startswith("robot_reach"):
            return node.module.removeprefix("robot_reach").lstrip(".") or "__init__"
        return None
    package = current.split(".")[:-1] if "." in current else []
    package = package[: len(package) - (node.level - 1)] if node.level > 1 else package
    return ".".join(package + ([node.module] if node.module else [])) or "__init__"


class FunctionAudit(ast.NodeVisitor):
    """Walk one function body and record the first thing that makes it impure."""

    def __init__(self, module_globals: set[str]):
        self.reason: str | None = None
        self.calls_arm = False
        self.timed = False
        self.module_globals = module_globals

    def flag(self, why: str):
        if self.reason is None:
            self.reason = why

    def visit_Global(self, node):
        self.flag("global " + ",".join(node.names))

    def visit_Import(self, node):
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in IMPURE_MODULES:
                self.flag("imports " + alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        root = (node.module or "").split(".")[0]
        if root in IMPURE_MODULES:
            self.flag("imports " + (node.module or ""))
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if node.attr in ARM_CALLS:
            base = ast.unparse(node.value)
            if base.endswith("arm") or base.endswith("study.arm") or base == "self" and node.attr in {"fk", "ik"}:
                self.calls_arm = True
        if node.attr == "perf_counter":
            self.timed = True  # WHY not impure: a clock read only fills `timings`; the numbers it returns do not change
        elif node.attr in IMPURE_NAMES and node.attr not in {"save", "load", "time", "random", "run", "scene", "gui", "default_rng"}:
            self.flag("." + node.attr)
        if node.attr in {"server", "gui", "scene"}:
            self.flag("viser ." + node.attr)
        if isinstance(node.value, ast.Name) and node.value.id in IMPURE_MODULES and node.attr not in {"perf_counter", "dumps", "loads"}:
            self.flag(node.value.id + "." + node.attr)
        if node.attr in {"savez", "savez_compressed", "save", "load"} and ast.unparse(node.value) in {"np", "numpy"}:
            self.flag("np." + node.attr)
        if ast.unparse(node.value) == "np.random" and node.attr != "default_rng":
            self.flag("np.random." + node.attr + " (global random state)")
        self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "default_rng" and not node.args and not node.keywords:
            self.flag("np.random.default_rng() unseeded")
        if isinstance(node.func, ast.Name) and node.func.id in {"open", "print", "input", "exec", "eval"}:
            self.flag(node.func.id + "()")
        self.generic_visit(node)


def audit(fn: ast.FunctionDef, module_globals: set[str]) -> tuple[str, str]:
    visitor = FunctionAudit(module_globals)
    for stmt in fn.body:
        visitor.visit(stmt)
    timed = " (also reads the clock for timings)" if visitor.timed else ""
    if visitor.reason:
        return "impure", visitor.reason
    if visitor.calls_arm:
        return "pure-given-arm", "calls the arm's FK/IK" + timed
    return "pure", timed.strip(" ()")


def scan() -> dict:
    modules = {}
    for path in sorted(SRC.rglob("*.py")):
        name = module_name(path).removesuffix(".__init__") if path.name == "__init__.py" and path.parent != SRC else module_name(path)
        source = path.read_text()
        tree = ast.parse(source)
        eager, lazy, external = set(), set(), set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                top_level = node in tree.body
                if isinstance(node, ast.ImportFrom):
                    target = resolve(name, node)
                    if target is None:
                        external.add((node.module or "").split(".")[0])
                        continue
                    if target in ("", "__init__") and node.names:  # `from . import analyze, load`
                        targets = {alias.name for alias in node.names if (SRC / f"{alias.name}.py").exists()} or {"__init__"}
                    else:
                        targets = {target}
                    (eager if top_level else lazy).update(targets)
                else:
                    for alias in node.names:
                        if alias.name.startswith("robot_reach"):
                            (eager if top_level else lazy).add(alias.name.removeprefix("robot_reach.") or "__init__")
                        else:
                            external.add(alias.name.split(".")[0])
        lazy -= eager
        module_globals = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        functions = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                verdict, why = audit(node, module_globals)
                functions.append({"name": node.name, "line": node.lineno, "lines": node.end_lineno - node.lineno + 1,
                                  "verdict": verdict, "why": why, "kind": "function"})
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        verdict, why = audit(item, module_globals)
                        functions.append({"name": f"{node.name}.{item.name}", "line": item.lineno,
                                          "lines": item.end_lineno - item.lineno + 1, "verdict": verdict, "why": why,
                                          "kind": "method"})
        modules[name] = {
            "path": str(path.relative_to(ROOT)),
            "layer": LAYERS.get(name, "arms" if name.startswith("robots") else "?"),
            "lines": len(source.splitlines()),
            "eager": sorted(eager - {name}), "lazy": sorted(lazy - {name}),
            "external": sorted(external - {"__future__", ""}),
            "functions": functions,
        }
    return modules


def dot(modules: dict) -> str:
    lines = ['digraph robot_reach {', '  rankdir=LR; splines=true; nodesep=0.18; ranksep=0.9;',
             '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#8c959f"];',
             '  edge [color="#57606a", arrowsize=0.6];']
    by_layer = defaultdict(list)
    for name, m in modules.items():
        if name in ("__init__", "robots"):
            continue
        by_layer[m["layer"]].append(name)
    for layer in LAYER_ORDER:
        names = by_layer.get(layer, [])
        if not names:
            continue
        total = sum(modules[n]["lines"] for n in names)
        lines.append(f'  subgraph cluster_{layer} {{ label="{layer} ({total:,} lines)"; fontname="Helvetica-Bold"; fontsize=12; '
                     f'style="rounded,filled"; fillcolor="{LAYER_COLORS[layer]}"; color="#d0d7de";')
        for n in sorted(names):
            m = modules[n]
            pure = sum(f["verdict"] == "pure" for f in m["functions"])
            lines.append(f'    "{n}" [label="{n}\\n{m["lines"]} lines · {pure}/{len(m["functions"])} pure", fillcolor="white"];')
        lines.append("  }")
    for name, m in modules.items():
        if name in ("__init__", "robots"):
            continue
        for target in m["eager"]:
            if target in modules and target not in ("__init__", "robots"):
                lines.append(f'  "{name}" -> "{target}";')
        for target in m["lazy"]:
            if target in modules and target not in ("__init__", "robots"):
                lines.append(f'  "{name}" -> "{target}" [style=dashed, color="#cf222e"];')
    lines.append("}")
    return "\n".join(lines)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    modules = scan()
    graph = dot(modules)
    (OUT / "imports.dot").write_text(graph)
    subprocess.run(["dot", "-Tsvg", str(OUT / "imports.dot"), "-o", str(OUT / "imports.svg")], check=True)

    layer_lines = Counter()
    verdicts = Counter()
    layer_verdicts = defaultdict(Counter)
    for m in modules.values():
        layer_lines[m["layer"]] += m["lines"]
        for f in m["functions"]:
            verdicts[f["verdict"]] += 1
            layer_verdicts[m["layer"]][f["verdict"]] += 1
    names = {f"{mod}.{f['name']}": (m["path"], f["line"]) for mod, m in modules.items() for f in m["functions"]}
    classes = {}
    for mod, m in modules.items():
        for node in ast.parse((ROOT / m["path"]).read_text()).body:
            if isinstance(node, ast.ClassDef):
                classes[f"{mod}.{node.name}"] = f"{m['path']}:{node.lineno}"
    duplicates = {group: [{"name": n, "where": f"{names[n][0]}:{names[n][1]}" if n in names else classes.get(n, "(docs/proposals/point_sets.py)")}
                          for n in members] for group, members in DUPLICATE_GROUPS.items()}
    upward = []  # an import that points from a lower layer to a higher one (engine -> viewer, generators -> engine ...)
    rank = {layer: i for i, layer in enumerate(LAYER_ORDER)}
    for name, m in modules.items():
        for kind in ("eager", "lazy"):
            for target in m[kind]:
                if target in modules and rank.get(modules[target]["layer"], 0) > rank.get(m["layer"], 0) and m["layer"] != "cli":
                    upward.append({"from": name, "to": target, "kind": kind, "from_layer": m["layer"], "to_layer": modules[target]["layer"]})
    report = {"modules": modules, "layer_lines": dict(layer_lines), "verdicts": dict(verdicts),
              "layer_verdicts": {k: dict(v) for k, v in layer_verdicts.items()}, "duplicates": duplicates, "upward_imports": upward,
              "total_lines": sum(layer_lines.values())}
    (OUT / "layout.json").write_text(json.dumps(report, indent=1))

    print(f"{len(modules)} modules, {report['total_lines']:,} lines")
    for layer in LAYER_ORDER:
        v = layer_verdicts[layer]
        print(f"  {layer:<11} {layer_lines[layer]:>6,} lines   functions: {v['pure']:>3} pure  {v['pure-given-arm']:>3} pure-given-arm  {v['impure']:>3} impure")
    print(f"  all         functions: {dict(verdicts)}")
    print("upward imports (a lower layer reaching up):")
    for u in upward:
        print(f"  {u['from']} ({u['from_layer']}) -> {u['to']} ({u['to_layer']}) [{u['kind']}]")
    print("duplicated helpers:")
    for group, members in duplicates.items():
        print(f"  {group}: " + ", ".join(f"{d['name']} @ {d['where']}" for d in members))
    return 0


if __name__ == "__main__":
    sys.exit(main())
