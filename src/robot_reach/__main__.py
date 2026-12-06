"""Command line.

    python -m robot_reach examples            # compute (or reuse) all examples (five + two URDF arms), view them
    python -m robot_reach run ur5e rr         # compute + save + PNG figures
    python -m robot_reach view out/ur5e       # view saved results
    python -m robot_reach rest shoulder3      # the rest-pose explorer (spec: an example, file.py:func or module:func)
    python -m robot_reach ready ur5e_belt     # ready / rest pose by a weighted sum: weights as sliders (robot_reach.ready)
    python -m robot_reach mounting map.npz    # robot mounting height over a belt (robot_reach.mounting); --demo for the toy five-bar
    python -m robot_reach placement out/ur5e_urdf   # robot placement: the base pose covering the most of a box (robot_reach.placement)
    python -m robot_reach compare out/ur3e out/ur5e out/ur10e   # compare finished analyses in one scene (robot_reach.compare_viewer)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "out"


def _run(names, out: Path, fresh: bool):
    from . import analyze, load
    from .analyze import RESULT_SCHEMA
    from .examples import EXAMPLES, analyze_urdf_example, urdf_examples

    results = {}
    urdf = urdf_examples(out)
    for name in names:
        if name in urdf["missing"]:
            print(f"{name}: skipped, {urdf['missing'][name]}", flush=True)
            continue
        folder = out / (urdf["found"][name][2] if name in urdf["found"] else name)
        if not fresh and (folder / "result.json").exists():
            try:
                schema = json.loads((folder / "result.json").read_text()).get("schema")
                if schema != RESULT_SCHEMA:  # an older layout still loads, but lacks what is new: recompute
                    raise ValueError(f"saved as {schema}, now {RESULT_SCHEMA}")
                results[name] = load(folder)
                print(f"{name}: reused {folder}", flush=True)
                continue
            except Exception as exc:  # stale schema -> recompute
                print(f"{name}: recomputing ({exc})", flush=True)
        t = time.perf_counter()
        if name in urdf["found"]:
            path, tip, _ = urdf["found"][name]
            print(f"{name}: computing from {path} (numeric IK, ~1-2 min) ...", flush=True)
            res = analyze_urdf_example(path, tip, name)
        else:
            factory, kwargs = EXAMPLES[name]
            res = analyze(factory(), **kwargs)
        res.save(folder)
        try:
            from .plots import save_figures

            save_figures(res, folder / "figures")
        except ImportError:
            pass
        print(f"{name}: computed in {time.perf_counter() - t:.1f} s -> {folder}", flush=True)
        print(json.dumps(res.summary(), indent=None)[:600], flush=True)
        results[name] = res
    return results


def _load_spec(spec: str):
    """A rest-study factory: an example name (examples.REST_EXAMPLES), ``/abs/file.py:func`` or ``module:func``."""
    from .examples import REST_EXAMPLES

    if spec in REST_EXAMPLES:
        return REST_EXAMPLES[spec]
    if ":" not in spec:
        raise SystemExit(f"rest: {spec!r} is not an example ({', '.join(REST_EXAMPLES)}) nor file.py:func / module:func")
    where, func = spec.rsplit(":", 1)
    if where.endswith(".py"):
        import importlib.util

        path = Path(where).resolve()
        sys.path.insert(0, str(path.parent))
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[path.stem] = module
        mod_spec.loader.exec_module(module)
    else:
        import importlib

        module = importlib.import_module(where)
    return getattr(module, func)


def rest_main(argv) -> int:
    """``rest <spec> [--poses F] [--candidates F] [viewer options]``: see robot_reach.rest_viewer.cli."""
    from .rest_viewer import cli, with_pose_files

    ap = argparse.ArgumentParser(prog="robot_reach rest", add_help=False)
    ap.add_argument("spec")
    ap.add_argument("--poses", type=Path, action="append", default=[], help="robot_msgs named-poses JSON (repeatable)")
    ap.add_argument("--candidates", type=Path, action="append", default=[], help="candidates JSON (repeatable)")
    if not argv or argv[0] in ("-h", "--help"):
        ap.print_help()
        return cli(lambda: None, ["--help"])
    a, rest = ap.parse_known_args(argv)
    factory = _load_spec(a.spec)
    return cli(lambda: with_pose_files(factory(), a.poses, a.candidates), rest)


URDF_EXAMPLE_NAMES = ("ur5e (URDF)", "ur5e + 2F-85 (URDF)")


def main(argv=None) -> int:
    from .examples import EXAMPLES

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "rest":
        return rest_main(argv[1:])
    if argv and argv[0] == "ready":
        from .ready_viewer import cli as ready_cli

        return ready_cli(argv[1:])
    if argv and argv[0] == "mounting":
        from .mounting_viewer import cli as mounting_cli

        return mounting_cli(argv[1:])
    if argv and argv[0] == "placement":
        from .placement_viewer import cli as placement_cli

        return placement_cli(argv[1:])
    if argv and argv[0] == "compare":
        from .compare_viewer import cli as compare_cli

        return compare_cli(argv[1:])

    ap = argparse.ArgumentParser(prog="robot_reach")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("run", "examples"):
        p = sub.add_parser(cmd)
        if cmd == "run":
            p.add_argument("arms", nargs="+", choices=[*EXAMPLES, *URDF_EXAMPLE_NAMES, "all"])
        p.add_argument("--out", type=Path, default=DEFAULT_OUT)
        p.add_argument("--fresh", action="store_true", help="recompute even if a saved result exists")
        p.add_argument("--port", type=int, default=0)
        p.add_argument("--no-view", action="store_true")
    u = sub.add_parser("urdf", help="reachability of every kinematic chain of a URDF")
    u.add_argument("urdf", type=Path)
    u.add_argument("--tip", action="append", help="only this tip link (repeatable)")
    u.add_argument("--floor", type=float, default=None, help="floor height (m) for collision")
    u.add_argument("--full", action="store_true", help="the full default sampling (slow with numeric IK)")
    u.add_argument("--out", type=Path, default=DEFAULT_OUT)
    u.add_argument("--port", type=int, default=0)
    u.add_argument("--no-view", action="store_true")
    v = sub.add_parser("view")
    v.add_argument("folders", nargs="+", type=Path)
    v.add_argument("--port", type=int, default=0)
    for p in (sub.choices["run"], sub.choices["examples"], v, u):
        p.add_argument("--arm", help="which arm to open first")
        p.add_argument("--select", help="x,y,z: preselect the nearest workspace point (a scripted click)")
        p.add_argument("--solution", type=int, default=1, help="which of that point's solutions to show")
    a = ap.parse_args(argv)

    from .viewer import ReachViewer

    if a.cmd == "view":
        from . import load

        results = {f.name: load(f) for f in a.folders}
        _open(ReachViewer, results, a)
        return 0
    if a.cmd == "urdf":
        from .urdf import analyze_chains

        t = time.perf_counter()
        results = analyze_chains(a.urdf, a.tip, floor_z=a.floor, quick=not a.full)
        for name, res in results.items():
            folder = a.out / "urdf" / a.urdf.stem / name.split(" ")[0]
            res.save(folder)
            print(f"{name}: {json.dumps(res.summary().get('reach', {}))[:300]} -> {folder}", flush=True)
        print(f"{len(results)} chain(s) in {time.perf_counter() - t:.1f} s", flush=True)
        if not a.no_view:
            _open(ReachViewer, results, a)
        return 0
    if a.cmd == "examples":
        names = [*EXAMPLES, *URDF_EXAMPLE_NAMES]
    else:
        names = [*EXAMPLES, *URDF_EXAMPLE_NAMES] if "all" in a.arms else a.arms
    results = _run(names, a.out, a.fresh)
    if not a.no_view:
        _open(ReachViewer, results, a)
    return 0


def _open(ReachViewer, results, a):
    if a.arm:
        results = {a.arm: results[a.arm], **{k: v for k, v in results.items() if k != a.arm}}
    viewer = ReachViewer(results, port=a.port)
    if a.select:
        viewer.select_nearest([float(v) for v in a.select.split(",")], a.solution)
    viewer.run()


if __name__ == "__main__":
    sys.exit(main())
