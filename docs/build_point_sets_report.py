"""Build the landing report for named point sets + generators: reports/point-sets-landed-2026-12-06.html.

    uv run --project /home/bam/robot_reach python /home/bam/robot_reach/docs/build_point_sets_report.py media <viser-evidence-dir> <saved-results-dir>...
    uv run --project /home/bam/robot_reach python /home/bam/robot_reach/docs/build_point_sets_report.py

`media` imports screenshots from headless-viser runs (the real viewer: `python -m robot_reach view out/point_sets_ur5e`,
driven by the skill's review_viser.py with real checkbox toggles) into reports/media/point-sets-landed-2026-12-06/
(gitignored) and stitches the four toggle states into a looping hero (mp4 + gif, ffmpeg). The page step reads the
saved result out/point_sets_ur5e (made by docs/proposals/point_sets.py) for every number on it, and the levels
"after" number is recomputed here; the "before" numbers are the run on main @ ec659fe (quoted, with where they came
from). The page links its media relatively, so it stays a small text file in reports/.
"""

from __future__ import annotations

import html
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-12-06"
NAME = f"point-sets-landed-{DATE}"
MEDIA = ROOT / "reports" / "media" / NAME
PAGE = ROOT / "reports" / f"{NAME}.html"
REL = f"media/{NAME}"
RESULT = ROOT / "out" / "point_sets_ur5e"
OUTPUT = MEDIA / "point_sets_output.txt"  # docs/proposals/point_sets.py's printed output, copied in by `media`

# The four toggle states of the review run, in order: (file prefix in the evidence dir, caption).
STATES = [
    ("02-all-sets", "every set shown: the 106 mm bubble, the belt's 25 mm voxels poking out of its edge"),
    ("04-belt-and-poses", "bubble unticked: the dense belt, drop_bin, and three pose frames (green dot = reachable, red = not)"),
    ("06-poses-only", "belt unticked too: only the drop point and the pose frames"),
    ("09-all-again", "both ticked again"),
]

BEFORE = {  # main @ ec659fe, tests/test_levels_not_tested.py's belt and graspnet set, run 2026-12-06
    "points": 117, "orientations": 384, "top_down_tested": 0, "levels_ge_top_down": 115, "untested": "(no such idea)"}
FAILING_FIRST = """8 failed on main @ ec659fe (tests/test_checked_ik.py + tests/test_levels_not_tested.py):
test_ready_candidates_never_keep_a_lying_ik_answer           AssertionError (the lying slot kept)
test_ready_zone_configurations_never_mark_a_lying_answer_valid AssertionError
test_goal_workspace_configurations_never_mark_a_lying_answer_valid AssertionError
test_fibonacci_set_never_claims_top_down                      AssertionError: a level was claimed with none of its orientations tested
(+4 that use the new names: checked_inverse, from_rotations, subsets)
8 passed on the landed code."""


def import_media(evidence: Path, saved: list[Path]) -> None:
    MEDIA.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, (prefix, _caption) in enumerate(STATES):
        src = next(evidence.glob(f"{prefix}*-page.png"))
        dst = MEDIA / f"state-{i}.png"
        shutil.copy(src, dst)
        frames.append(dst)
    narrow = next(evidence.glob("*responsive-900x1000-page.png"))
    shutil.copy(narrow, MEDIA / "narrow.png")
    for folder in saved:
        shutil.copy(next(folder.glob("00-initial-*-page.png")), MEDIA / f"saved-{folder.name}.png")
    listing = MEDIA / "frames.txt"
    listing.write_text("".join(f"file '{f.name}'\nduration 1.6\n" for f in frames) + f"file '{frames[-1].name}'\n")
    common = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing)]
    subprocess.run(common + ["-vf", "scale=1280:-2,format=yuv420p", "-r", "10", str(MEDIA / "hero.mp4")], check=True, cwd=MEDIA)
    subprocess.run(common + ["-vf", "scale=720:-2:flags=lanczos", "-r", "5", str(MEDIA / "hero.gif")], check=True, cwd=MEDIA)
    listing.unlink()
    printed = subprocess.run([sys.executable, str(ROOT / "docs" / "proposals" / "point_sets.py")], capture_output=True, text=True, check=True)
    OUTPUT.write_text(printed.stdout)  # re-run (~4 min): the page quotes this run's output, never a pasted one


def levels_after() -> dict:
    import robot_reach as reach
    from robot_reach.generators import frames, orientations, points
    from robot_reach.robots import ur5e

    belt_pose = frames.pose(frames.rotations_about_axis(2, np.deg2rad(30.0)), (0.45, 0.10, 0.05))
    belt = points.posed(points.box_lattice((0.40, 0.60, 0.0), 0.05), belt_pose)
    oriented = reach.OrientationSet.from_rotations(
        frames.frames_from_axis(-orientations.fibonacci_directions(64, "graspnet"), orientations.rolls(6)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = reach.reach_map(ur5e(), belt, oriented)
    lv = m.levels()
    return {"points": len(belt), "orientations": len(oriented), "top_down_tested": int(oriented.top_down.sum()),
            "levels_ge_top_down": int((lv >= 4).sum()), "untested": str(m.untested_levels())}


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def build() -> Path:
    import robot_reach as reach

    result = reach.load(RESULT)
    doc = json.loads((RESULT / "result.json").read_text())
    rows = []
    for name in result.points:
        s = result.set_summary(name) if name != "bubble" else None
        m = result.points[name]
        if name == "bubble" or s["kind"] == "points":
            lv = m.levels()
            step = result.point_set(name).step or result.config.get("step")
            share = " · ".join(f"{reach.LEVEL_NAMES[k]} {100 * np.mean(lv >= k):.1f} %" for k in (3, 4, 5, 6))
            rows.append(f"<tr><td><code>{esc(name)}</code></td><td>{m.n_positions:,} pt{'s' if m.n_positions != 1 else ''}" + (f" @ {step * 1000:.0f} mm" if step and m.n_positions > 1 else "")
                        + f"</td><td>{m.n_orientations}</td><td>{share}</td><td>{m.seconds:.1f} s</td></tr>")
        else:
            verdict = f"✓ {s['ik_solutions']} IK solutions" if s["reachable"] else f"✗ {s['codes']}"
            rows.append(f"<tr><td><code>{esc(name)}</code></td><td>pose</td><td>1 (its own)</td><td>{esc(verdict)}</td><td>{m.seconds:.3f} s</td></tr>")
    files = sorted(p.relative_to(RESULT).as_posix() for p in RESULT.rglob("*") if p.is_file())
    after = levels_after()
    output = OUTPUT.read_text() if OUTPUT.exists() else "(run docs/proposals/point_sets.py)"
    captions = "".join(f"<figure><img src='{REL}/state-{i}.png' alt='{esc(c)}'><figcaption>{i + 1}. {esc(c)}</figcaption></figure>"
                       for i, (_p, c) in enumerate(STATES))
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Point sets landed</title><style>
:root{{--bg:#fbfbfa;--fg:#1d2126;--mute:#5c6670;--line:#dde1e5;--card:#fff;--ok:#2ea043;--bad:#d62828;--code:#f2f4f6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#15171a;--fg:#e6e8eb;--mute:#9aa4ad;--line:#2c3137;--card:#1c1f23;--code:#23272c}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif}}main{{max-width:1080px;margin:0 auto;padding:24px 16px 64px}}
h1{{font-size:26px;margin:0 0 6px}}h2{{font-size:19px;margin:36px 0 10px;border-top:1px solid var(--line);padding-top:18px}}
.verdict{{font-size:17px;background:var(--card);border:1px solid var(--line);border-left:4px solid var(--ok);padding:12px 14px;border-radius:6px}}
pre{{background:var(--code);padding:12px;border-radius:6px;overflow-x:auto;font-size:12.5px;line-height:1.45}}code{{font-size:.92em}}
table{{border-collapse:collapse;width:100%;font-size:13.5px;display:block;overflow-x:auto}}td,th{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}}
figure{{margin:0}}img,video{{max-width:100%;border:1px solid var(--line);border-radius:6px}}figcaption{{color:var(--mute);font-size:13px;margin:4px 0 14px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:14px}}.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:14px}}
.small{{color:var(--mute);font-size:13px}}.bad{{color:var(--bad)}}.ok{{color:var(--ok)}}
</style></head><body><main>
<h1>Named point sets + pure generators: landed</h1>
<p class=small>robot_reach · {DATE} · built by docs/build_point_sets_report.py from out/point_sets_ur5e (closed-form UR5e)</p>
<p class=verdict><b><code>reach.analyze(arm, points=[...])</code> checks a dense belt, a drop point and exact poses with the same engine and
orientation set as the bubble, saves each as <code>sets/&lt;name&gt;.reach.npz</code>, and the viewer shows/hides each set</b> — on
<code>main</code>; plus <code>robot_reach.generators</code> (pure, bit-identical), the "not tested" level fix and every IK call re-checked.
Full suite 200 passed (172 before, +28).</p>

<h2>Hero: show / hide each named set (the real viewer)</h2>
<video src="{REL}/hero.mp4" autoplay muted loop playsinline controls poster="{REL}/state-0.png"></video>
<p class=small>Four states captured from <code>python -m robot_reach view out/point_sets_ur5e</code> in headless Chrome, toggled through
the Workspace panel's Point sets checkboxes (stepped capture, 1.6 s per state). GIF fallback: <a href="{REL}/hero.gif">hero.gif</a>.</p>
<div class=grid>{captions}</div>
<figure><img src="{REL}/narrow.png" alt="900 px wide"><figcaption>900 px viewport: the rows wrap, nothing clipped.</figcaption></figure>

<h2>Before / after: the API</h2>
<div class=two><div><p><b>Before</b> (the proposal's prototype, outside src/)</p><pre>{esc('''import robot_reach as rr
from robot_reach.sampling import fit_grid, fk_cloud
# a PointSet / bubble / lattice / pose written in the script
maps = {s.name: rr.reach_map(arm, s.positions, s.orientations or shared)
        for s in sets}                      # nothing saved with the result,
# no viewer, ready/goals call arm.inverse directly''')}</pre></div>
<div><p><b>After</b> (on main)</p><pre>{esc('''import robot_reach as reach
from robot_reach import points

result = reach.analyze(arm, points=[
    points.lattice("belt", belt, step=0.025),
    points.point("drop_bin", (0.30, -0.45, 0.30)),
    points.pose("pick_center", tool_pose),
])
result.points["belt"].levels()
result.workspace("belt").top_down.sample(3, rng)
more = result.with_points(points.point("bin2", xyz))   # new result
result.save("out/ur5e")      # + sets/<name>.reach.npz''')}</pre></div></div>
<table><tr><th>Added</th><th>What</th></tr>
<tr><td><code>robot_reach.points</code></td><td><code>PointSet</code>, <code>bubble</code>, <code>lattice</code> (pose=), <code>point</code>, <code>pose</code>, <code>poses</code>, <code>from_named_poses</code>, <code>from_interests</code>, <code>check_name</code>, <code>flatten</code>, <code>grid_for_cloud</code></td></tr>
<tr><td><code>analyze(..., points=)</code></td><td>sets solved after the bubble; a set named "bubble" IS the grid</td></tr>
<tr><td><code>ReachResult</code></td><td><code>.points</code>, <code>.point_set(name)</code>, <code>.set_summary(name)</code>, <code>.with_points(*sets)</code>, <code>.add_points</code> (alias), <code>.workspace(name="bubble")</code>, fields <code>point_sets</code>, <code>set_maps</code></td></tr>
<tr><td><code>robot_reach.generators</code></td><td><code>frames</code>, <code>orientations</code>, <code>points</code> (numpy only, purity test)</td></tr>
<tr><td><code>OrientationSet</code></td><td><code>from_rotations(R, approach, subsets=)</code>, <code>subsets</code> field, <code>subset(name)</code>, <code>tested(name)</code>, <code>top_down</code> (<code>four_dof</code> kept)</td></tr>
<tr><td><code>ReachMap.untested_levels()</code></td><td>levels the orientation set cannot judge</td></tr>
<tr><td><code>reach.checked_inverse(arm, T)</code></td><td>the engine's per-target re-check, now used by ready + goals too</td></tr></table>
<p class=small>Nothing renamed or removed. Result schema stays <code>robot_reach.result.v3</code> (additive); a folder saved before point sets
loads with the bubble alone (committed fixture tests/fixtures/golden/result_v3_ur5e). Saved out/ur5e and out/bam_fb_v2 load with the same
level counts as their result.json and display (below).</p>

<h2>The run: UR5e bubble + dense belt + exact poses</h2>
<table><tr><th>Set</th><th>Points</th><th>Orientations</th><th>Answer</th><th>Solve</th></tr>{''.join(rows)}</table>
<p class=small>Saved: {esc(', '.join(files))}</p>
<pre>{esc(output)}</pre>

<h2>Bug: levels() claimed top-down with no top-down orientation tested</h2>
<table><tr><th></th><th>Orientation set</th><th>top-down orientations tested</th><th>points levels() called ≥ top-down</th><th>untested levels</th></tr>
<tr><td class=bad>before (main @ ec659fe)</td><td>graspnet 64 Fibonacci views × 6 rolls = {BEFORE['orientations']}</td><td>{BEFORE['top_down_tested']}</td><td class=bad><b>{BEFORE['levels_ge_top_down']} of {BEFORE['points']}</b></td><td>{BEFORE['untested']}</td></tr>
<tr><td class=ok>after</td><td>the same, via <code>OrientationSet.from_rotations</code></td><td>{after['top_down_tested']}</td><td class=ok><b>{after['levels_ge_top_down']} of {after['points']}</b></td><td>{esc(after['untested'])} = top-down, hemisphere, dexterous: "not tested" in the legend</td></tr></table>
<p class=small>Fix: an empty orientation subset is "not tested"; the level ladder stops below it (never promotes past it), workspace(kind) is False,
score is NaN, ReachableWorkspace regions follow the subsets. The default tilt-ring set is unchanged (its top-down ring is exact).
Adding the exact approach as ring 0 makes top-down tested again (test).</p>

<h2>Bug: three IK calls skipped the engine's re-checks</h2>
<p><code>ready.candidates</code>, <code>ready.zone_configurations</code> and <code>goals.workspace_configurations</code> called <code>arm.inverse</code>
and believed its OK. They now call <code>reach.checked_inverse</code> (limits, FK round trip, duplicates, collision codes; torque off as before).
Failing-first: a shoulder3 whose IK adds one lying slot (OK, in limits, wrong pose).</p>
<pre>{esc(FAILING_FIRST)}</pre>

<h2>Generators: one pure home, same numbers</h2>
<p>Routed through <code>robot_reach.generators</code>: <code>OrientationSet.sample</code>, <code>Box.grid</code>, <code>fit_grid</code> / <code>fit_shapes</code>,
<code>voxel_keys</code>, sampling's and placement's Fibonacci spheres, <code>viewer.box_positions</code>, <code>WorkBox.local_points</code>,
<code>ready.tool_down</code>; <code>viewer.rpy_matrix</code> and <code>placement.rpy_matrices</code> are robot_msgs' <code>euler_to_matrix</code>.
Every one compared against numbers frozen from main before the move: bit-identical, except placement's own Fibonacci copy, which had drifted
2e-14 from sampling's and is now sampling's. Kept as copies on purpose: <code>urdf.rpy_matrix</code> (urdf.py stays stdlib + numpy, its own
test), <code>viewer.matrix_rpy</code> / <code>wxyz_matrix</code> (robot_msgs' versions differ by 5e-12 / 1e-15, not bit-identical). The purity
test catches outside imports (incl. <code>from ..arm</code>), print/IO/clock, global state and writes into arguments, and goes red on a planted mutant.</p>

<h2>Saved results still display</h2>
<div class=two><figure><img src="{REL}/saved-viser-saved-ur5e-2.png" alt="out/ur5e"><figcaption>out/ur5e (saved 2026-11-30): loads, same level counts.</figcaption></figure>
<figure><img src="{REL}/saved-viser-bamfb-new-2.png" alt="out/bam_fb_v2"><figcaption>out/bam_fb_v2: loads, rebuilds the arm from bam_ws, 353 reachable · 3 top-down as saved.
One blob-URL 404 in the console on load; it happens on main @ ec659fe too (3 of 4 runs), not from this change.</figcaption></figure></div>

<h2>Decision surface</h2>
<ul>
<li><b>Done and proved:</b> the API above, 200 tests green, the prototype on the real API (output above), headless-viser review PASS on the toggles.</li>
<li><b>Decided for you</b> (undo: <code>git revert</code> the commits):
 "not tested" is reported per level, but <code>levels()</code> stays an int ladder that stops below the untested rung (no new level key, so every
 <code>levels() &gt;= k</code> stays correct) · a set named "bubble" in <code>points=</code> replaces the grid; elsewhere "bubble" is reserved ·
 <code>with_points</code> needs the live arm · re-saving a result into its folder deletes that folder's stale <code>sets/*.reach.npz</code> ·
 the ready/goals re-check runs with torque off (they score torque themselves) · goals' numeric-IK path keeps its own check.</li>
<li><b>Left (next):</b> Ask-here's Compute box / Drop POI still replace the layer instead of adding a set; clicking a set's voxel does not open
the solution stepper yet; <code>placement.ReachGrid</code> could read a dense set instead of nearest voxels.</li>
<li><b>Not in this lane:</b> moving placement/mounting/ready/goals out, a separate robot_generators repo (step 2), PyPI, the viewer compare mode.</li>
</ul>
</main></body></html>"""
    PAGE.write_text(page)
    return PAGE


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "media":
        import_media(Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]])
    print(build())
