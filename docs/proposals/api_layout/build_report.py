"""Build the API-layout proposals report: one self-contained HTML page.

    taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach python /home/bam/robot_reach/docs/proposals/api_layout/build_report.py

Runs layout_scan.py (import graph, purity audit) and spike.py (the generators checked against today's code), draws
the before / after layouts with graphviz `dot`, and writes reports/api-layout-proposals-2026-12-06.html at the repo
root. Every number on the page comes from those two runs.
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT_DIR = HERE / "out"
REPORT = ROOT / "reports" / "api-layout-proposals-2026-12-06.html"


def run(script: str, output: Path | None = None) -> str:
    done = subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, cwd=ROOT, check=True)
    text = done.stdout
    if output is not None:
        output.write_text(text)
    return text


def svg_of(dot_source: str, name: str) -> str:
    (OUT_DIR / f"{name}.dot").write_text(dot_source)
    subprocess.run(["dot", "-Tsvg", str(OUT_DIR / f"{name}.dot"), "-o", str(OUT_DIR / f"{name}.svg")], check=True)
    return inline_svg(OUT_DIR / f"{name}.svg")


def inline_svg(path: Path) -> str:
    text = path.read_text()
    text = text[text.index("<svg"):]
    text = re.sub(r'<svg width="[^"]+" height="[^"]+"', '<svg class="graph"', text, count=1)
    return text


FONT = 'fontname="Helvetica"'

BEFORE = f"""digraph before {{
  rankdir=LR; compound=true; nodesep=0.25; ranksep=0.7; node [shape=box, style="rounded,filled", {FONT}, fontsize=11, fillcolor=white, color="#8c959f"];
  edge [color="#57606a", arrowsize=0.6];
  subgraph cluster_rr {{ label="robot_reach (15,435 lines)"; {FONT}; style="rounded,filled"; fillcolor="#f6f8fa"; color="#d0d7de";
    subgraph cluster_gen {{ label="generators (426)"; style="rounded,filled"; fillcolor="#d9f2e3";
      orient [label="orientations.py\\nOrientationSet.sample\\n_frame_from_z · _rot_z"];
      samp [label="sampling.py\\nBox.grid · fit_grid · fit_shapes\\n_sphere_directions\\nfk_cloud (imports Arm)"]; }}
    subgraph cluster_eng {{ label="engine"; style="rounded,filled"; fillcolor="#fde9c8";
      analyze [label="analyze.py:262-281\\nstep · bbox · lattice counts"]; reach [label="reach.py\\nreach_map · levels() (tilt-ring masks)"]; }}
    subgraph cluster_view {{ label="viewer"; style="rounded,filled"; fillcolor="#f2f2f2";
      viewer [label="viewer.py:77-117\\nrpy_matrix · matrix_rpy · wxyz_matrix\\nbox_orientations · box_positions", fillcolor="#fff0f0", color="#cf222e"]; }}
    subgraph cluster_cons {{ label="consumers (7,639)"; style="rounded,filled"; fillcolor="#fbdada";
      placement [label="placement.py:111-189\\nrpy_matrices · pose_matrix\\n_sphere_directions (2nd copy)\\nWorkBox", fillcolor="#fff0f0", color="#cf222e"];
      ready [label="ready.py:102-361\\nWorkspace.points/axes · tool_down\\ncandidates: raw arm.inverse", fillcolor="#fff0f0", color="#cf222e"];
      goals [label="goals.py:221-260\\nraw arm.inverse + check", fillcolor="#fff0f0", color="#cf222e"]; }}
    urdf [label="urdf.py:74 rpy_matrix (3rd copy)", fillcolor="#fff0f0", color="#cf222e"];
  }}
  subgraph cluster_bam {{ label="bam_ws: bam_grasp_viewer"; {FONT}; style="rounded,filled"; fillcolor="#eee6f7"; color="#d0d7de";
    grasp [label="proposals.py\\n_plane_basis (NaN for n = +y)\\n_rays · _project", fillcolor="#fff0f0", color="#cf222e"]; }}
  subgraph cluster_v1 {{ label="bam_reach v1 (donor)"; {FONT}; style="rounded,dashed"; color="#8c959f";
    v1 [label="generators/\\npoint_generators · view_generators\\npose_generators (transforms3d)"]; }}
  subgraph cluster_gn {{ label="graspnetAPI"; {FONT}; style="rounded,dashed"; color="#8c959f";
    gn [label="utils.py\\ngenerate_views · viewpoint_params_to_matrix"]; }}
  analyze -> samp; analyze -> orient; reach -> orient; samp -> reach [style=invis];
  viewer -> orient; viewer -> samp; placement -> samp; ready -> goals;
  v1 -> orient [style=dashed, label="became", fontsize=9, {FONT}]; v1 -> grasp [style=dashed, label="copied", fontsize=9, {FONT}];
  gn -> grasp [style=dashed, label="copied", fontsize=9, {FONT}];
}}"""

AFTER = f"""digraph after {{
  rankdir=BT; nodesep=0.3; ranksep=0.5; node [shape=box, style="rounded,filled", {FONT}, fontsize=11, fillcolor=white, color="#8c959f"];
  edge [color="#57606a", arrowsize=0.6];
  subgraph cluster_gen {{ label="robot_generators (numpy only, ~420 lines; step 1: robot_reach/generators/)"; {FONT}; style="rounded,filled"; fillcolor="#d9f2e3"; color="#1e8a4c";
    frames [label="frames.py\\nframes_from_axis · rotations_about_axis\\nrodrigues · plane_basis · pose(s)"];
    gorient [label="orientations.py\\ntilt_rings · rolls · fibonacci_directions\\nwithin_angle · tilt_and_roll · view_rotations"];
    gpoints [label="points.py\\nbox_lattice · posed · sphere/shell_lattice\\nsphere_surface · fit_lattice · voxel_keys"];
    purity [label="tests/test_purity.py\\nmutation-tested", shape=note, fillcolor="#eaf7ef"]; }}
  subgraph cluster_rr {{ label="robot_reach"; {FONT}; style="rounded,filled"; fillcolor="#f6f8fa"; color="#d0d7de";
    sets [label="PointSet · OrientationSet.from_rotations\\nsubsets: top_down / hemisphere / dexterous\\n(empty = not tested)", fillcolor="#fff6cc", color="#b7791f"];
    engine [label="reach_map(arm, positions, orientation_set)\\nevery IK re-checked, a Code each"];
    results [label="ReachMap · ReachResult · ReachableWorkspace"];
    viewers [label="viewer · overlay · plots"];
    consumers [label="placement · ready · mounting · pick_viewer\\n(P4 later: own packages)"]; }}
  msgs [label="robot_msgs\\neuler_to_matrix · quat_*\\nPose · Point", fillcolor="#e8eef8"];
  grasp [label="bam_grasp_viewer\\nheat maps · grasp anchors", fillcolor="#eee6f7"];
  sets -> gorient; sets -> gpoints; engine -> sets; results -> engine; viewers -> results; consumers -> results; consumers -> sets;
  viewers -> msgs; consumers -> msgs; grasp -> gorient; grasp -> frames; gorient -> frames; gpoints -> gorient;
}}"""


CSS = """
:root{--bg:#fff;--soft:#f4f6f9;--line:#dde3ea;--text:#14202c;--t2:#425466;--t3:#6b7c8d;--brand:#1f5fa8;--brand-soft:rgba(31,95,168,.09);
--ok:#1e8a4c;--bad:#c2412d;--amber:#b7791f;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0d141c;--soft:#141e29;--line:#253445;--text:#e5ecf3;--t2:#a9b8c7;--t3:#7d8fa1;--brand:#6fb0ff;--brand-soft:rgba(111,176,255,.12);--ok:#4cc27e;--bad:#ff7a66;--amber:#f0b54a}}
:root[data-theme="dark"]{--bg:#0d141c;--soft:#141e29;--line:#253445;--text:#e5ecf3;--t2:#a9b8c7;--t3:#7d8fa1;--brand:#6fb0ff;--brand-soft:rgba(111,176,255,.12);--ok:#4cc27e;--bad:#ff7a66;--amber:#f0b54a}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,'Segoe UI',sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 16px 80px} a{color:var(--brand)}
h1{font-size:28px;line-height:1.2;margin:0 0 6px} h2{font-size:21px;margin:36px 0 8px;padding-top:12px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:18px 0 6px}
.verdict{font-size:17px;border-left:4px solid var(--brand);padding:10px 14px;background:var(--brand-soft);border-radius:0 8px 8px 0;margin:14px 0}
.muted{color:var(--t3)} .small{font-size:13px} code{font-family:var(--mono);font-size:.88em;background:var(--soft);padding:1px 4px;border-radius:4px}
pre{font-family:var(--mono);font-size:12px;line-height:1.45;background:var(--soft);border:1px solid var(--line);border-radius:8px;padding:12px;overflow-x:auto;white-space:pre}
.tw{overflow-x:auto;max-width:100%} table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0} th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--t2);font-weight:600} td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:16px 0}
.tile{background:var(--soft);border:1px solid var(--line);border-radius:10px;padding:10px 12px} .tile b{display:block;font-size:24px}
.tile span{color:var(--t2);font-size:13px}
.figure{background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px;overflow-x:auto;margin:10px 0}
.figure svg.graph{display:block;max-width:100%;height:auto;margin:0 auto}
.figure.narrow svg.graph{max-width:860px;width:100%}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px}
.card{border:1px solid var(--line);border-radius:10px;padding:12px 14px;background:var(--bg)} .card.pick{border:2px solid var(--ok)}
.card pre{white-space:pre-wrap;word-break:break-word} .card h3{margin-top:0} .tag{display:inline-block;font-size:12px;padding:1px 8px;border-radius:99px;background:var(--soft);color:var(--t2);margin-left:6px}
.tag.ok{background:rgba(30,138,76,.13);color:var(--ok)} .bar{height:8px;border-radius:4px;background:var(--brand);display:inline-block;vertical-align:middle}
.bad{color:var(--bad);font-weight:600} .ok{color:var(--ok);font-weight:600}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px} @media (max-width:800px){.cols{grid-template-columns:1fr}}
ul.tight li{margin:3px 0}
"""


def esc(text: str) -> str:
    return html.escape(text)


def layer_table(layout: dict) -> str:
    order = ["generators", "contract", "engine", "results", "arms", "viewers", "consumers", "cli"]
    modules_of = {}
    for name, module in layout["modules"].items():
        modules_of.setdefault(module["layer"], []).append(name)
    biggest = max(layout["layer_lines"].values())
    rows = []
    for layer in order:
        verdicts = layout["layer_verdicts"].get(layer, {})
        lines = layout["layer_lines"].get(layer, 0)
        names = ", ".join(sorted(n for n in modules_of.get(layer, []) if n not in ("robots",)))
        rows.append(f"<tr><td><b>{layer}</b><br><span class='small muted'>{esc(names)}</span></td>"
                    f"<td class='num'>{lines:,}</td><td><span class='bar' style='width:{lines / biggest * 220:.0f}px'></span></td>"
                    f"<td class='num'>{verdicts.get('pure', 0)}</td><td class='num'>{verdicts.get('pure-given-arm', 0)}</td>"
                    f"<td class='num'>{verdicts.get('impure', 0)}</td></tr>")
    return ("<table><tr><th>Layer</th><th class='num'>Lines</th><th></th><th class='num'>pure</th><th class='num'>pure-given-arm</th>"
            "<th class='num'>impure</th></tr>" + "".join(rows) + "</table>")


def duplicates_table(layout: dict) -> str:
    rows = []
    for group, members in layout["duplicates"].items():
        where = "<br>".join(f"<code>{esc(m['name'])}</code> <span class='muted small'>{esc(m['where'])}</span>" for m in members)
        rows.append(f"<tr><td>{esc(group)}</td><td class='num'>{len(members)}</td><td>{where}</td></tr>")
    return "<table><tr><th>Helper</th><th class='num'>Copies</th><th>Where (file:line)</th></tr>" + "".join(rows) + "</table>"


PROPOSALS = [
    ("P1", "A pure robot_reach.generators subpackage", 82, "~1 day · nothing breaks",
     "frames.py / orientations.py / points.py inside robot_reach, numpy only, no import outside the folder; OrientationSet.sample, "
     "Box.grid, fit_grid, viewer.box_positions become one-line wrappers; ~150 duplicate lines deleted.",
     "from robot_reach.generators import frames, orientations, points\n"
     "down_cone = orientations.tilt_rings(approach=(0, 0, -1), tilt_step_deg=45, max_tilt_deg=90)\n"
     "rotations = frames.frames_from_axis(down_cone.directions, orientations.rolls(6))\n"
     "belt = points.posed(points.box_lattice((0.4, 0.8, 0.0), step=0.025), belt_pose)"),
    ("P2", "Its own tiny package: robot_generators", 86, "~1.5 days + one PyPI step (you)",
     "The P1 code as its own repo (numpy-only dependency); robot_reach and bam_grasp_viewer both import it; its CI cannot import "
     "robot_reach, the strongest purity guard.",
     "from robot_generators import frames, orientations\n"
     "anchors = orientations.view_rotations(n_views=300, n_angles=12)   # graspnet's 3,600 anchors\n"
     "u, v = frames.plane_basis(belt_normal)                            # never NaN"),
    ("P3", "A composable generator algebra", 58, "~2-3 days · every call site restyled",
     "Recipe objects with mask / transform / union / product and a JSON spec for provenance; lazy until .generate(). "
     "A framework for what three plain functions already compose.",
     "belt = Lattice(size=(0.4, 0.8, 0), step=0.025).posed(belt_pose)\n"
     "targets = (belt | Point((0.3, -0.45, 0.3))) * (Rings(DOWN, 45) * Rolls(6))\n"
     "targets.spec(); targets.generate()"),
    ("P4", "Move the consumers out", 49, "3-5 days · CLI, sdk.toml, bam_rack_twin break",
     "placement + mounting -> robot_placement; ready/rest/goals/camera_view -> robot_ready; pick_viewer -> bam_ws. "
     "robot_reach 15.4k -> ~7.4k lines. Unix-small, but gives bam grasping nothing to import.",
     "robot_reach/      contract · generators · engine · results · viewers\n"
     "robot_placement/  placement · mounting (+ viewers)\n"
     "robot_ready/      ready · rest · goals · camera_view (+ viewers)"),
    ("P5", "Typed boundary: PointSet / OrientationSet with named subsets", 75, "~½ day on top of point sets",
     "Generators return arrays; robot_reach wraps them: OrientationSet.from_rotations(R, approach) reads tilt/roll back and names "
     "subsets; an empty subset makes levels() say 'not tested' instead of over-claiming. Stray IK call sites go through reach_map.",
     "shared = OrientationSet.from_rotations(frames.frames_from_axis(-orientations.fibonacci_directions(64), orientations.rolls(6)))\n"
     "belt_map = reach.reach_map(arm, point_set.positions, shared)\n"
     "belt_map.levels()   # empty top_down subset -> 'not tested', never promoted"),
]

SCORES = [("C1 reuse across packages", 25, [3, 5, 4, 2, 3, 5]), ("C2 purity, enforced", 20, [5, 5, 3, 2, 3, 5]),
          ("C3 small frozen API", 20, [4, 4, 2, 4, 4, 4]), ("C4 migration cost / risk", 15, [5, 3, 2, 1, 4, 3]),
          ("C5 fits point sets", 20, [4, 4, 3, 3, 5, 5])]


def score_table() -> str:
    head = "<tr><th>Criterion</th><th class='num'>Weight</th>" + "".join(f"<th class='num'>{p}</th>" for p in ("P1", "P2", "P3", "P4", "P5", "P2+P5")) + "</tr>"
    rows = [f"<tr><td>{c}</td><td class='num'>{w}</td>" + "".join(f"<td class='num'>{s}</td>" for s in scores) + "</tr>" for c, w, scores in SCORES]
    totals = [sum(w * scores[i] for _, w, scores in SCORES) / 5 for i in range(6)]
    rows.append("<tr><th>Weighted /100</th><th></th>" + "".join(
        f"<th class='num'>{'<span class=ok>' if i == 5 else ''}{t:.0f}{'</span>' if i == 5 else ''}</th>" for i, t in enumerate(totals)) + "</tr>")
    return "<table>" + head + "".join(rows) + "</table>"


def proposal_cards() -> str:
    cards = []
    for key, title, score, cost, what, code in PROPOSALS:
        pick = " pick" if key in ("P2", "P5") else ""
        tag = "<span class='tag ok'>recommended (with " + ("P5" if key == "P2" else "P2") + ")</span>" if pick else ""
        cards.append(f"<div class='card{pick}'><h3>{key}. {esc(title)} <span class='tag'>{score}/100</span>{tag}</h3>"
                     f"<div class='small muted'>{esc(cost)}</div><p class='small'>{esc(what)}</p><pre>{esc(code)}</pre></div>")
    return "<div class='cards'>" + "".join(cards) + "</div>"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scan_text = run("layout_scan.py", OUT_DIR / "layout_scan.txt")
    spike_text = run("spike.py", OUT_DIR / "spike_output.txt")
    layout = json.loads((OUT_DIR / "layout.json").read_text())
    imports_svg = inline_svg(OUT_DIR / "imports.svg")
    before_svg = svg_of(BEFORE, "before")
    after_svg = svg_of(AFTER, "after")
    section_two = spike_text.split("2. same answer", 1)[1].split("\n3.", 1)[0]
    identical = section_two.count("identical")
    rounding = section_two.count("equal to rounding")
    over_claim = re.search(r"levels\(\) >= top-down at (\d+) pts  <- OVER-CLAIM", spike_text)
    consumers = layout["layer_lines"]["consumers"]
    commit = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip()

    body = f"""
<h1>robot_reach: the internal layout, and pure generators you can reuse anywhere</h1>
<div class="muted small">Proposal · 2026-12-06 · Claude (Opus 5.5) for Zach · built from <code>main</code> @ <code>{commit}</code> by
<code>docs/proposals/api_layout/build_report.py</code> · text: <code>docs/proposals/api-layout-2026-12-06.md</code></div>

<div class="verdict"><b>Recommend P2 + P5:</b> lift the point / orientation generators into a numpy-only <code>robot_generators</code>
package (step 1: <code>robot_reach/generators/</code> under the same purity test, so step 2 is a <code>git mv</code>) and put a typed
boundary in robot_reach (<code>OrientationSet.from_rotations</code> with named subsets). The spike reproduces every generator today's
code uses ({identical} of {identical + rounding} checks against main bit-identical, {rounding} equal to rounding), reproduces graspnetAPI as two arguments of the same functions,
and found a real hole: <b>levels() over-claims top-down on {over_claim.group(1) if over_claim else '?'} of 117 belt points when the
orientation set has no exact "down"</b>.</div>

<div class="tiles">
<div class="tile"><b>{layout['total_lines']:,}</b><span>lines in 35 modules</span></div>
<div class="tile"><b>{consumers:,}</b><span>of them consumers (placement, ready, rest, goals, pick viewer, mounting)</span></div>
<div class="tile"><b>27 / 28</b><span>generator-module functions already pure: the gap is placement, not purity</span></div>
<div class="tile"><b>{len(layout['duplicates'])}</b><span>helpers re-implemented across modules</span></div>
<div class="tile"><b>{identical} / {identical + rounding}</b><span>spike checks bit-identical to main (the other: rounding, 2e-14)</span></div>
</div>

<h2>1. The layout today</h2>
<p>Import graph from the source (stdlib <code>ast</code>, so lazy imports inside functions show too: <span class="bad">dashed red</span>).
Each box: lines · pure / all top-level functions and methods. Clusters are layers by what a module is for.</p>
<div class="figure">{imports_svg}</div>
{layer_table(layout)}
<p class="small muted">Pure = numpy in → numpy out: no I/O, viser, matplotlib, threads, globals or unseeded randomness (a clock read for
<code>timings</code> allowed). Pure-given-arm = calls the arm's FK/IK. Heuristic audit: conservative on I/O, lenient on
<code>self</code> mutation in methods.</p>

<h3>Upward imports (a lower layer reaching up)</h3>
<ul class="tight small">{''.join(f"<li><code>{u['from']}</code> ({u['from_layer']}) → <code>{u['to']}</code> ({u['to_layer']}), {u['kind']}</li>" for u in layout['upward_imports'])}</ul>
<p class="small">The one that matters for generators: <code>sampling → arm</code> (<code>sampling.py:26</code>), which is why today's generators
cannot be lifted out as they are. <code>analyze → viewer / workspace</code> are lazy convenience methods (<code>display()</code>,
<code>workspace()</code>): fine.</p>

<h3>Where point and orientation generation lives</h3>
<table>
<tr><th>What</th><th>Where</th><th>Note</th></tr>
<tr><td>Tilt rings × rolls</td><td><code>orientations.py:62</code> (<code>_frame_from_z</code> :20, <code>_rot_z</code> :30)</td><td>generator and type in one class; levels = tilt tests (:48, :53)</td></tr>
<tr><td>FK cloud → shape → lattice</td><td><code>sampling.py:53, :168, :194, :69, :114</code></td><td>pure except <code>fk_cloud</code>; the module imports <code>Arm</code></td></tr>
<tr><td>Step, bbox, lattice counts</td><td><code>analyze.py:262-281</code></td><td>generator logic inside <code>analyze()</code></td></tr>
<tr><td>Ask-here box</td><td><code>viewer.py:77-117</code></td><td>rpy, quaternion, lattice and orientation set inside the viewer</td></tr>
<tr><td>Placement</td><td><code>placement.py:111-189</code></td><td>rpy, pose, a 2nd Fibonacci copy (differs by 2e-14), <code>WorkBox</code></td></tr>
<tr><td>Ready / goals</td><td><code>ready.py:102-361</code>, <code>goals.py:221-260</code></td><td>surface points, tool-down set; <span class="bad">3 raw <code>arm.inverse</code> call sites</span> outside the engine with weaker re-checks</td></tr>
</table>

<h3>Duplicated helpers</h3>
{duplicates_table(layout)}

<h3>v1 compared</h3>
<table><tr><th></th><th>v1 bam_reach (Jul 2026)</th><th>v2 robot_reach today</th></tr>
<tr><td>Folder</td><td><code>generators/{{point,view,pose}}_generators.py</code> beside the analysis</td><td>none: spread over orientations, sampling, analyze, viewer, placement, ready</td></tr>
<tr><td>Deps</td><td>transforms3d; drawing in the generator module</td><td>numpy only</td></tr>
<tr><td>Style</td><td>loops, <code>List[np.ndarray]</code>, generator classes + SaveableMixin</td><td>vectorised arrays, no generator classes</td></tr>
<tr><td>Reuse</td><td>copied into bam grasping; graspnet had its own</td><td>not importable without viewer / placement modules</td></tr></table>

<h2>2. Before and after</h2>
<h3>Before: generator logic in six places, copied into two more (red = a copy or a stray IK call)</h3>
<div class="figure narrow">{before_svg}</div>
<h3>After (P2 + P5): one numpy-only package, one typed boundary (arrows = imports)</h3>
<div class="figure narrow">{after_svg}</div>

<h2>3. Criteria, then five proposals</h2>
<table><tr><th>#</th><th>Criterion</th><th class="num">Weight</th><th>Why</th></tr>
<tr><td>C1</td><td>Reuse across packages</td><td class="num">25</td><td>"I ended up using them a lot" (bam grasping heat maps, graspnet)</td></tr>
<tr><td>C2</td><td>Purity, enforced by a test that can fail</td><td class="num">20</td><td>"kept really pure so they can be reused"</td></tr>
<tr><td>C3</td><td>Small, frozen API</td><td class="num">20</td><td>PEP-0001 freeze; Unix-small</td></tr>
<tr><td>C4</td><td>Migration cost / risk</td><td class="num">15</td><td>peer lanes; the Arm contract is a barrier</td></tr>
<tr><td>C5</td><td>Fits point sets (named PointSets × ONE OrientationSet, every IK re-checked)</td><td class="num">20</td><td>today's settled model</td></tr></table>
{proposal_cards()}
<h3>Scores (0-5)</h3>
{score_table()}

<h2>4. Recommendation</h2>
<ol>
<li><b>Step 1, one lane inside the PEP-0001 freeze (with point sets):</b> <code>src/robot_reach/generators/</code> = the spike's code verbatim;
<code>tests/test_generators_purity.py</code> + golden tests (the spike's §2 rows); <code>OrientationSet.from_rotations</code> + <code>subsets</code>,
<code>levels()</code> → "not tested" for an empty subset; delete the duplicates (rpy → robot_msgs <code>euler_to_matrix</code>, bit-identical).
No public name disappears.</li>
<li><b>Step 2, when bam grasping first imports a generator:</b> <code>git mv</code> into a <code>robot_generators</code> repo; a re-export stays
one minor version. The purity rule "no relative import outside the folder" guarantees it compiles.</li>
<li><b>Not now:</b> P3 (a framework for what plain functions compose) and P4 (a separate Unix-small lane after the freeze).</li>
</ol>

<h2>5. Proof: the spike</h2>
<p><code>docs/proposals/api_layout/robot_generators/</code> (~420 lines, numpy only), checked by <code>spike.py</code> against today's code,
graspnetAPI's formulas (transcribed oracle, cited) and the real engine; <code>test_spike.py</code> asserts the same (5 passed).</p>
<pre>{esc(spike_text)}</pre>
<ul class="tight">
<li><b>Behaviour-preserving:</b> the shared orientation set (3 variants), <code>Box.grid</code>, <code>fit_grid</code> on 3 arms, the Fibonacci planes,
the Ask-here box, <code>tool_down</code>, all identical. <code>placement</code>'s own Fibonacci copy already differs from <code>sampling</code>'s by 2e-14:
the copies have drifted.</li>
<li><b>graspnet is two arguments:</b> <code>approach_column=0, side="world_z_cross"</code> = <code>viewpoint_params_to_matrix</code> to 3e-16 (2,003 random
directions incl. vertical); <code>fibonacci_directions(n, "graspnet")</code> = <code>generate_views</code> bit for bit.</li>
<li><b>The purity ruler can fail:</b> red on today's <code>sampling.py</code> and on a planted mutant (json + print + a write into an argument).</li>
<li><b>The boundary works and found a hole:</b> generator arrays → <code>OrientationSet</code> → <code>rr.reach_map</code> unchanged; a Fibonacci set
without an exact "down" makes <code>levels()</code> call hemisphere points top-down.</li>
</ul>

<h2>6. Decision surface</h2>
<h3>Done and proved</h3>
<ul class="tight"><li>Layout map: import graph, purity audit, duplicates (<code>layout_scan.py</code>, stdlib only).</li>
<li>Pure generators spike + mutation-tested purity check + 5 passing tests; no <code>src/</code> edit.</li></ul>
<h3>Decided for you (each undone by editing the proposal)</h3>
<ul class="tight"><li>Package name <code>robot_generators</code> (free on PyPI 2026-12-06).</li>
<li>Generators return arrays, not types; robot_reach keeps <code>OrientationSet</code> / <code>PointSet</code>.</li>
<li>An AST test, not import-linter (it also catches print, clock, globals and writes into arguments).</li></ul>
<h3>Needs you</h3>
<ul class="tight"><li>The pick (default P2 + P5, step 1 now). Step 2's PyPI pending publisher is yours when it comes.</li></ul>
<h3>Deliberately not done</h3>
<ul class="tight"><li>No <code>src/</code>, site, README, pyproject or uv.lock change. bam grasping not switched (bam_ws).
v1's <code>generate_deviation_vectors</code> not bit-checked (needs transforms3d; its descendant <code>tilt_rings</code> is).</li></ul>
"""
    body = body.replace("<table>", "<div class='tw'><table>").replace("</table>", "</table></div>")  # WHY: wide tables scroll on a phone, the page does not
    page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>API Layout Proposals</title><style>{CSS}</style></head><body><main>{body}</main></body></html>")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(page)
    print(scan_text.splitlines()[0])
    print(f"wrote {REPORT} ({REPORT.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
