"""The generators' purity contract as a check: an ast walk over a generators package (stdlib only, imports nothing it checks).

    python3 tests/purity.py src/robot_geometry_utils

A violation is any of:
- an import outside ALLOWED (numpy, math, re, collections, dataclasses, typing, __future__, and the package's own modules),
- a call to a name in FORBIDDEN_CALLS (open, print, input, eval, exec, __import__, breakpoint),
- an attribute in FORBIDDEN_ATTRIBUTES (file and clock access, global random state, in-place writes to files),
- a `global` / `nonlocal` statement,
- assignment into a function argument (`argument[...] = ...`, `argument.x = ...`): generators return new arrays.

WHY an ast test and not import-linter: import-linter checks only imports (rule 1). Rules 2-5 are where a
"helper" quietly grows a print, a clock or an in-place write; this file is 100 lines and needs no dependency.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ALLOWED = {"numpy", "math", "re", "collections", "dataclasses", "typing", "__future__"}
FORBIDDEN_CALLS = {"open", "print", "input", "eval", "exec", "__import__", "breakpoint", "compile"}
FORBIDDEN_ATTRIBUTES = {"perf_counter", "time", "sleep", "save", "savez", "savez_compressed", "load", "loadtxt", "savetxt",
                        "tofile", "fromfile", "write_text", "read_text", "seed", "random", "rand", "randn", "shuffle"}


def violations_in(path: Path, package: str) -> list[str]:
    tree = ast.parse(path.read_text())
    found = []

    def report(node, what):
        found.append(f"{path.name}:{node.lineno}: {what}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED:
                    report(node, f"imports {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and (node.module or "").split(".")[0] not in ALLOWED | {package}:
                report(node, f"imports from {node.module}")
            elif node.level == 1 and node.module and not (path.parent / f"{node.module.split('.')[0]}.py").exists():
                report(node, f"imports .{node.module} from outside the package (it would not come along if lifted out)")
            elif node.level >= 2:  # `from ..arm import Arm`: the parent package, which would not come along either
                report(node, f"imports {'.' * node.level}{node.module or ''} from outside the package")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            report(node, f"calls {node.func.id}()")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES:
            text = ast.unparse(node)
            # allowed: an explicit Generator passed in (`rng.random`), never numpy's global state (`np.random.random`)
            if text in ("np.random", "numpy.random"):
                continue  # the module itself; `np.random.default_rng(seed)` is fine, `np.random.rand` is caught by its own name
            if text.startswith(("np.", "numpy.", "time.", "os.")) or node.attr in {"perf_counter", "write_text", "read_text", "tofile"}:
                report(node, f"uses {text}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            report(node, f"{type(node).__name__.lower()} {', '.join(node.names)}")
        elif isinstance(node, ast.FunctionDef):
            arguments = {a.arg for a in node.args.args + node.args.kwonlyargs} - {"self", "cls"}
            for inner in ast.walk(node):
                targets = inner.targets if isinstance(inner, ast.Assign) else [inner.target] if isinstance(inner, ast.AugAssign) else []
                for target in targets:
                    root = target
                    while isinstance(root, (ast.Subscript, ast.Attribute)):
                        root = root.value
                    if isinstance(root, ast.Name) and root.id in arguments and root is not target:
                        report(inner, f"writes into argument {root.id!r} ({ast.unparse(target)})")
    return found


def violations(package_dir: Path) -> list[str]:
    package_dir = Path(package_dir)
    out = []
    for path in sorted(package_dir.rglob("*.py")):
        out += violations_in(path, package_dir.name)
    return out


if __name__ == "__main__":
    problems = violations(Path(sys.argv[1]))
    print("\n".join(problems) or "pure: no violations")
    sys.exit(1 if problems else 0)
