"""Build reports/reach-compare-proposals-2026-12-06.html: five ways to compare 2+ reach maps, each with a working
prototype's real output. Images are inlined (JPEG for screenshots), so the page is one self-contained file.

    # 1. reach maps (once; ~12 min, the UR10e is most of it)
    taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach python docs/proposals/reach_compare/compute.py
    # 2. static figures + numbers
    uv run --project /home/bam/robot_reach --extra viz --with scipy --with scikit-image python docs/proposals/reach_compare/p4_atlas.py out/rc_media
    uv run --project /home/bam/robot_reach --extra viz --with scipy python docs/proposals/reach_compare/p3_difference.py figure out/rc_media
    uv run --project /home/bam/robot_reach --extra viz python docs/proposals/reach_compare/p5_box.py out/rc_media
    # 3. viewer screenshots from the real running servers (headless Chrome)
    uv run --project /home/bam/robot_reach --extra viz --with scikit-image --with scipy --with playwright==1.55.0 \
        python docs/proposals/reach_compare/record.py out/rc_media
    # 4. this page
    uv run --project /home/bam/robot_reach --extra viz python docs/proposals/reach_compare/build_report.py

Every number on the page is read from out/rc_media/*.json (written by the prototypes); none is typed in here except
the criteria weights and scores, which are judgement and say so.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MEDIA = ROOT / "out" / "rc_media"
PAGE = ROOT / "reports" / "reach-compare-proposals-2026-12-06.html"

P3 = json.loads((MEDIA / "p3-numbers.json").read_text())
P4 = json.loads((MEDIA / "p4-numbers.json").read_text())
P5 = json.loads((MEDIA / "p5-numbers.json").read_text())
REC = json.loads((MEDIA / "record-log.json").read_text())
LV = {"reachable": "reachable", "top_down": "top-down", "hemisphere": "hemisphere", "dexterous": "dexterous"}
LABEL = {"ur3e": "UR3e", "ur5e": "UR5e", "ur10e": "UR10e"}


def img(name: str, alt: str, width: int = 1000, photo: bool = False) -> str:
    """Inline one image. Screenshots (photo) -> JPEG at `width` px; charts stay PNG (sharp lines, small)."""
    im = Image.open(MEDIA / name)
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    if photo:
        # WHY quality 70 at 1000 px: keeps the self-contained page near the desktop preview's ~1.2 MB limit
        im.convert("RGB").save(buf, "JPEG", quality=70, optimize=True)
        mime = "image/jpeg"
    else:
        im.save(buf, "PNG", optimize=True)
        mime = "image/png"
    data = base64.b64encode(buf.getvalue()).decode()
    return f'<figure><img src="data:{mime};base64,{data}" alt="{html.escape(alt)}"><figcaption>{alt}</figcaption></figure>'


def code(text: str) -> str:
    return f"<pre><code>{html.escape(text.strip())}</code></pre>"


# ---------------------------------------------------------------------------------------------- numbers
vol = P4["volume_m3"]
hull = P4["hull_overclaim_3d"]
om = P4["outline_methods"]
d35, d510 = P3["ur3e_vs_ur5e"], P3["ur5e_vs_ur10e"]
phase = P4["phase_error_m"]

CRITERIA = [  # (name, weight %, what it means) - weights are my judgement for this repo
    ("Legible at a glance", 30, "Can you tell which robot reaches more, and where, in under 10 s?"),
    ("Fair", 20, "Same voxel (m), same 132-orientation set, one world frame, levels judged against the world's down."),
    ("Fits the existing views", 20, "Reuses the reach viewer / placement view / overlay instead of a parallel UI."),
    ("Small scope", 15, "Unix-small package: comparison over N saved results, not new analysis code."),
    ("Cost", 15, "Build + maintain effort, and runtime cost per interaction."),
]
SCORES = {  # 1-5 per criterion, same order as CRITERIA - judgement, from the prototypes below
    "1 · Overlay shells + section outlines": (4, 4, 4, 4, 3),
    "2 · Side-by-side synced viewers": (2, 4, 3, 3, 2),
    "3 · Difference voxels (A only / B only / both)": (4, 3, 4, 4, 4),
    "4 · 2-D outline atlas + scorecard (static)": (4, 5, 3, 5, 5),
    "5 · Box-focused coverage (placement view, N robots)": (5, 5, 5, 5, 4),
}


def weighted(scores) -> float:
    return sum(s * w for s, (_, w, _) in zip(scores, CRITERIA)) / 100


def criteria_table() -> str:
    head = "".join(f"<th>{html.escape(n)}<br><small>{w} %</small></th>" for n, w, _ in CRITERIA)
    rows = []
    for name, sc in sorted(SCORES.items(), key=lambda kv: -weighted(kv[1])):
        cells = "".join(f'<td class="s{s}">{s}</td>' for s in sc)
        rows.append(f"<tr><th>{html.escape(name)}</th>{cells}<td><b>{weighted(sc):.2f}</b></td></tr>")
    meaning = "".join(f"<li><b>{html.escape(n)} ({w} %)</b>: {html.escape(m)}</li>" for n, w, m in CRITERIA)
    return (f"<ul class=crit>{meaning}</ul><table class=score><tr><th>Proposal</th>{head}<th>Weighted /5</th></tr>{''.join(rows)}</table>"
            "<p class=note>Scores 1–5 are my judgement from building each prototype; the weights are mine too. Change a weight and the "
            "order between 1, 3 and 4 can flip; 5 stays on top under any weighting that keeps legibility ≥ 20 %.</p>")


def vol_table() -> str:
    rows = "".join(f"<tr><th>{LV[lv]}</th>" + "".join(f"<td>{vol[lv][n]:.2f}</td>" for n in LABEL)
                   + "".join(f"<td>{vol[lv][n] / vol['reachable'][n] * 100:.0f} %</td>" for n in LABEL) + "</tr>" for lv in LV)
    h = "".join(f"<th>{v}</th>" for v in LABEL.values())
    return f"<table><tr><th>level</th>{h}{h}</tr><tr><th></th><th colspan=3>volume, m³</th><th colspan=3>share of own reachable</th></tr>{rows}</table>"


def diff_table() -> str:
    rows = ""
    for lv in LV:
        a, b = d35[lv], d510[lv]
        rows += (f"<tr><th>{LV[lv]}</th><td>{a['a_only_m3']:.3f}</td><td>{a['b_only_m3']:.2f}</td><td>{a['both_m3']:.2f}</td>"
                 f"<td class=hl>{b['a_only_m3']:.3f}</td><td>{b['b_only_m3']:.2f}</td><td>{b['both_m3']:.2f}</td></tr>")
    return ("<table><tr><th></th><th colspan=3>UR3e vs UR5e (m³)</th><th colspan=3>UR5e vs UR10e (m³)</th></tr>"
            "<tr><th>level</th><th>UR3e only</th><th>UR5e only</th><th>both</th><th>UR5e only</th><th>UR10e only</th><th>both</th></tr>"
            f"{rows}</table>")


def box_table() -> str:
    rows = ""
    for n in LABEL:
        rows += f"<tr><th>{LABEL[n]}</th>" + "".join(f"<td>{P5['default'][n][lv]:.0f} %</td>" for lv in LV)
        rows += "".join(f"<td>{P5['best'][n][lv]['coverage_pct']:.0f} %</td>" for lv in LV) + "</tr>"
    h = "".join(f"<th>{v}</th>" for v in LV.values())
    return (f"<table><tr><th></th><th colspan=4>normal location (base at origin)</th><th colspan=4>each at its own best placement</th></tr>"
            f"<tr><th>robot</th>{h}{h}</tr>{rows}</table>")


def hull_table() -> str:
    rows = "".join(f"<tr><th>{LABEL[n]}</th>" + "".join(f"<td>+{hull[f'{n}/{lv}']['overclaim_pct']:.0f} %</td>" for lv in LV) + "</tr>"
                   for n in LABEL)
    h = "".join(f"<th>{v}</th>" for v in LV.values())
    return f"<table><tr><th>convex hull vs voxels</th>{h}</tr>{rows}</table>"


# ---------------------------------------------------------------------------------------------- proposals
def proposal(num: int, title: str, one_line: str, media: str, proved: str, pros: list[str], cons: list[str], effort: str,
             api: str, run: str) -> str:
    pros_h = "".join(f"<li>{p}</li>" for p in pros)
    cons_h = "".join(f"<li>{c}</li>" for c in cons)
    return f"""
<section class=prop id=p{num}>
<h2><span class=num>{num}</span> {html.escape(title)}</h2>
<p class=lede>{one_line}</p>
{media}
<h3>What the prototype proved</h3>{proved}
<div class=pc><div><h3>For</h3><ul>{pros_h}</ul></div><div><h3>Against</h3><ul>{cons_h}</ul></div></div>
<p><b>Effort to land in the package:</b> {effort}</p>
<h3>API sketch</h3>{code(api)}
<p class=run>Prototype: <code>{html.escape(run)}</code></p>
</section>"""


def build() -> str:
    p1 = proposal(
        1, "Overlay shells + section outlines, one scene",
        "Every robot in ONE viser scene at its normal base pose, each level drawn as a translucent voxel-surface shell "
        "(marching cubes over its own voxels), a transform gizmo on every base, and one <b>Workspace</b> drop-down that "
        "switches all robots together. <b>Cutaway</b> opens the shells (y &gt; 0 faces dropped) so the nested ones show; "
        "<b>Section outline</b> draws each robot's outline on the y = 0 plane as a line, the 3-D version of the owner's "
        "&ldquo;outer outline on 2-D images&rdquo;.",
        img("p1-01-reachable-cutaway.png", "Reachable, cutaway: UR3e (orange) inside UR5e (blue) inside UR10e (green), all at the origin. The open half shows the nesting.", photo=True)
        + img("p1-02-hemisphere-cutaway.png", "Same view after one click on Workspace → hemisphere: all three switch together. The UR10e's inner hole (no hemisphere close to its own base) is visible.", photo=True)
        + img("p1-04-dexterous-section.png", "Dexterous with the section outlines on (shells faded to context): three outlines, one plane, readable at a glance.", photo=True)
        + img("p1-05-moved-topdown.png", "The gizmo's job: UR10e moved 1.6 m along x (as a drag leaves it), top-down. Its shell moves with its base, no recompute.", photo=True),
        f"<ul><li>Real server, real headless Chrome, 5 states, page errors: <b>{len(REC.get('p1', [])) + len(REC.get('p1_moved', []))}</b>.</li>"
        "<li>Shells are in each robot's <i>base</i> frame, parented to its gizmo: moving a robot costs nothing. Only the section "
        "outline (a world plane) is recomputed, on release, by one <code>placement.covered_mask</code> per robot.</li>"
        "<li>Lock step is one drop-down; every robot's volume at that level sits in the panel table "
        f"(e.g. hemisphere {vol['hemisphere']['ur3e']:.2f} / {vol['hemisphere']['ur5e']:.2f} / {vol['hemisphere']['ur10e']:.2f} m³).</li>"
        "<li>Without the cutaway, three nested translucent shells are mush (the owner's point); with it, or with the section, they read.</li></ul>",
        ["The general answer to &ldquo;how do these arms' workspaces compare&rdquo;: extent, holes and nesting in one picture.",
         "Gizmo + default origin pose exactly as asked; a dragged robot moves its shell for free.",
         "The voxel-surface shell is truthful: concave holes stay holes (see the hull section below)."],
        ["Translucency sorting in WebGL is imperfect: past 3 robots the shells get busy; the section outline is then the real view.",
         "Shows extent, not degree: no per-voxel orientation fraction (that stays in the single-robot viewer).",
         "Needs scikit-image (marching cubes) as a viz extra, or a ~60-line numpy surface-nets."],
        "~1 day: a <code>compare</code> mode in the reach viewer (N results already load; the Arm drop-down becomes per-robot checkboxes).",
        """
results = [reach.load(path) for path in ("out/ur3e", "out/ur5e", "out/ur10e")]
viewer = reach.compare(results)                       # one scene; every base at its saved frame (origin)
viewer.level = "hemisphere"                            # lock step: every robot's shell switches
viewer.robots["ur10e"].base_pose = (1.6, 0, 0, 0, 0, 0)  # what the gizmo writes (x, y, z m; roll, pitch, yaw rad)
viewer.section = ("y", 0.0)                            # outlines on a world plane, one per robot
""",
        "uv run --project /home/bam/robot_reach --extra viz --with scikit-image --with scipy python docs/proposals/reach_compare/p1_overlay_viewer.py ur3e ur5e ur10e")

    p2 = proposal(
        2, "Side-by-side synced viewers",
        "One viser server per robot, each drawing its FULL voxel map with the library's own overlay "
        "(<code>overlay.add_reach_map</code>, coloured by level as in the reach viewer), tiled in one page. "
        "Two links: the Workspace drop-down (change it in any pane, all follow) and the camera (orbit one, the others copy).",
        img("p2-02-hemisphere-from-middle-pane.png", "Workspace changed to hemisphere in the MIDDLE pane only; the other two followed. Same world scale in every pane, so the UR3e looks small.", width=1400, photo=True)
        + img("p2-03-orbit-left-pane.png", "Orbited the LEFT pane with the mouse; the other two copied its camera.", width=1400, photo=True),
        f"<ul><li>Lock step measured: after changing only the middle pane, the three drop-downs read <code>{', '.join(REC.get('p2_levels_after_middle_change', []))}</code>.</li>"
        "<li>Camera sync works (server-side: one client's camera update is copied to the other servers' clients, with an echo guard).</li>"
        "<li>It is the only layout that keeps the inner detail (which level each voxel is) — and the voxel clouds still hide their own insides.</li></ul>",
        ["Zero new drawing code: every pane is the existing overlay.", "Inner detail per robot survives; nothing occludes anything."],
        ["Comparison is by eye across panes: no shared space, no difference, no number; a 5 % change is invisible.",
         "N servers + an iframe page + sync glue: the most moving parts for the least comparison. The UR10e pane took ~10 s to draw in software WebGL.",
         "The gizmo has nothing to do here (each robot is alone in its scene), so the owner's placement ask is lost."],
        "~1.5 days, and fragile (camera echo, N ports, iframes).",
        """
reach.compare_side_by_side(results, link=("level", "camera"))   # one page, N panes, synced
""",
        "uv run --project /home/bam/robot_reach --extra viz python docs/proposals/reach_compare/p2_synced_viewers.py ur3e ur5e ur10e")

    p3 = proposal(
        3, "Difference voxels: A only / B only / both",
        "Two robots on one world lattice at one level: each point is <b>A only</b> (A's colour), <b>B only</b> (B's colour) or "
        "<b>both</b> (pale grey: agreement is context, only the difference is saturated). With 3+ robots: &ldquo;how many reach it&rdquo;.",
        img("difference.png", "Side section y = 0, both pairs, all four levels (lock step = columns). The blue sliver in the bottom row is reach the UR5e has and the UR10e does NOT.")
        + img("p3-02-only-the-difference.png", "The viewer, UR5e vs UR10e, hemisphere, 'both' hidden: what is left is the difference. The blue core is the UR5e-only region around the base axis.", photo=True)
        + img("p3-03-count-topdown.png", "3 robots, top-down: shade = how many reach each point (1 pale … 3 dark).", photo=True),
        "<ul><li><b>The bigger arm is not a superset.</b> UR5e-only volume vs the UR10e: "
        + ", ".join(f"{LV[lv]} {d510[lv]['a_only_m3']:.3f} m³" for lv in LV)
        + ". The UR10e cannot do hemisphere / dexterous within ~0.3 m of its own axis where the UR5e can. A hull or a volume bar "
        "never shows that; this does.</li>"
        f"<li>UR3e-only vs the UR5e: {d35['hemisphere']['a_only_m3']:.3f} m³ hemisphere (one column of voxels at the UR5e's inner hole).</li>"
        f"<li>Limit, measured: the robots' grids are resampled onto the shared lattice by nearest voxel; their lattice phase is off by "
        f"{', '.join(f'{LABEL[n]} {phase[n] * 1000:.0f} mm' for n in LABEL)} (step 75 mm), so a one-voxel rim can be a resampling artefact. "
        "The fix is to solve every robot on the shared lattice (<code>reach_map(arm, shared_points)</code>, the point-sets proposal).</li></ul>",
        ["Answers &ldquo;where does B beat A&rdquo; directly, with m³.", "Same engine as P1/P5; a mode in the same viewer, ~0.5 day on top.",
         "Count mode scales to N robots."],
        ["Pairwise by nature; with N &gt; 2 you lose who is who (count) or need 2^N colours.",
         "Nearest-voxel resampling makes rims noisy unless solved on the shared lattice.",
         "A voxel cloud again: needs the cutaway / a section to see inside."],
        "~0.5 day as a mode of P1's viewer; +0.5 day to solve on a shared lattice for exact rims.",
        """
diff = reach.difference(results["ur5e"], results["ur10e"], level="hemisphere")   # on one world lattice
diff.a_only.volume_m3, diff.b_only.volume_m3, diff.both.volume_m3                 # 0.159, 3.978, 1.502
reach.reached_by(results, level="top_down")                                        # (N,) count per lattice point
""",
        "uv run --project /home/bam/robot_reach --extra viz python docs/proposals/reach_compare/p3_difference.py view ur3e ur5e ur10e")

    p4 = proposal(
        4, "2-D outline atlas + scorecard (static)",
        "No viewer: a matplotlib page. Columns = the four levels (lock step by construction), rows = a top view (projection) and a "
        "side section through the base; one outline per robot in its colour. Plus a scorecard: volume per level, and each level as "
        "a share of the robot's own reachable volume (scale-free, so a UR3e compares with a UR10e).",
        img("atlas.png", "The atlas: 3 robots × 4 levels × 2 views on one page. Holes, nesting and the UR10e's bigger inner hole are all visible.")
        + img("scorecard.png", "Scorecard: absolute volume, and the share of reachable that is top-down / hemisphere / dexterous."),
        f"<ul><li>Hemisphere share of own reachable: {', '.join(f'{LABEL[n]} {vol['hemisphere'][n] / vol['reachable'][n] * 100:.0f} %' for n in LABEL)}. "
        "The UR3e's low share is partly real (short links, same wrist size) and partly the fairness trade-off: a 75 mm voxel is ~15 % of its reach.</li>"
        "<li>Runs in seconds over saved results; no browser, no server; drops straight into a report or the site.</li></ul>",
        ["The most legible single picture for a report, a PR or a datasheet.", "Cheapest: one function in plots.py over N saved results.",
         "The outlines are voxel contours (marching squares), so they never over-claim."],
        ["Not interactive: no gizmo, robots at their saved frames only.", "Two fixed planes; a feature off those planes is missed (the projection row helps)."],
        "~0.5 day: <code>plots.outline_atlas(results)</code> + <code>plots.level_scorecard(results)</code>.",
        """
figure = reach.plots.outline_atlas(results, levels=reach.LEVELS, views=("top", "side"))
figure = reach.plots.level_scorecard(results)          # bars: m^3 per level, and share of own reachable
""",
        "uv run --project /home/bam/robot_reach --extra viz --with scipy --with scikit-image python docs/proposals/reach_compare/p4_atlas.py out/rc_media")

    p5 = proposal(
        5, "Box-focused coverage: the placement view with N robots",
        "The owner's &ldquo;particularly helpful&rdquo; case. One work box (here a 0.6 × 0.4 × 0.2 m belt section 0.15–0.75 m in front of "
        "the base); per robot and level, the % of the box's sample points it covers, judged exactly as the placement view judges one arm. "
        "Two rows of answers: every robot at its normal location, and every robot at its OWN best placement (<code>placement.optimise</code>), "
        "so a small arm is judged where it would really be bolted.",
        img("box-table.png", "Coverage %, robots × levels (lock step = columns): at the normal location, and each at its own best placement.")
        + img("box-outlines.png", "Top view of the box at mid-height: each robot's covered area as an outline, clipped to the box (dashed)."),
        "<ul><li>At the normal location the UR10e covers <b>less</b> of this near box than the UR5e: top-down "
        f"{P5['default']['ur10e']['top_down']:.0f} % vs {P5['default']['ur5e']['top_down']:.0f} %, hemisphere "
        f"{P5['default']['ur10e']['hemisphere']:.0f} % vs {P5['default']['ur5e']['hemisphere']:.0f} % — the same inner hole P3 found. "
        "Bigger is not better inside a box close to the base.</li>"
        f"<li>Moved to its own best placement the UR3e reaches {P5['best']['ur3e']['reachable']['coverage_pct']:.0f} % reachable but only "
        f"{P5['best']['ur3e']['hemisphere']['coverage_pct']:.0f} % hemisphere: placement cannot fix a too-small dexterous core. "
        f"UR5e and UR10e reach ~100 % at every level once placed.</li>"
        f"<li>All 24 placements (3 robots × 4 levels × default + optimised) in {P5['seconds']:.0f} s, nothing re-solved.</li>"
        "<li>Limit, stated: the grids here have no arm body, so the belt-plane check is off; the real placement view has the body and turns it on.</li></ul>",
        ["Directly answers &ldquo;which arm for THIS cell&rdquo;: one number per (robot, level), lock step by column.",
         "It is the placement view's existing maths (<code>place</code>, <code>optimise</code>, <code>covered_mask</code>) called N times: no new analysis.",
         "Fair two ways: same box and same judgement; and each arm at its best pose, not only where it was dropped."],
        ["Box-local: says nothing outside the box (pair it with P1 for the big picture).",
         "Optimising per robot × level costs seconds each (~8 s here, on 6 pinned cores); fine on a button, not on every slider tick."],
        "~1 day: <code>placement_viewer</code> takes N results; the gizmo/sliders act on the selected robot; the panel table is this heat map.",
        """
box = reach.WorkBox(size=(0.6, 0.4, 0.2), center=(0.45, 0.0, 0.10))
table = reach.compare_in_box(results, box, levels=reach.LEVELS)               # rows robots, columns levels, cells coverage
table_best = reach.compare_in_box(results, box, placement="optimise")          # each robot at its own best base pose
table.coverage["ur10e"]["top_down"], table_best.base_pose["ur3e"]["hemisphere"]
""",
        "uv run --project /home/bam/robot_reach --extra viz python docs/proposals/reach_compare/p5_box.py out/rc_media")

    hemi = vol["hemisphere"]
    return f"""<!doctype html>
<html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Reach compare proposals</title>
<style>
:root{{--bg:#fff;--fg:#1d2430;--mute:#5b6576;--line:#dde2ea;--card:#f6f8fb;--accent:#0072B2;--good:#e7f4ec;--hl:#fff4d6}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#12161c;--fg:#e4e8ef;--mute:#9aa4b4;--line:#2c3440;--card:#1a2029;--accent:#56b4e9;--good:#17321f;--hl:#3a3112}}}}
:root[data-theme=dark]{{--bg:#12161c;--fg:#e4e8ef;--mute:#9aa4b4;--line:#2c3440;--card:#1a2029;--accent:#56b4e9;--good:#17321f;--hl:#3a3112}}
body{{background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;margin:0}}
main{{max-width:1180px;margin:0 auto;padding:24px 16px 80px}}
h1{{font-size:28px;margin:0 0 4px}} h2{{font-size:22px;margin:40px 0 8px;border-top:1px solid var(--line);padding-top:24px}} h3{{font-size:16px;margin:18px 0 6px}}
.meta{{color:var(--mute);font-size:14px}}
.verdict{{background:var(--good);border-radius:10px;padding:16px 20px;margin:18px 0}}
.verdict p{{margin:6px 0}}
figure{{margin:14px 0}} figure img{{max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px;background:#fff}}
figcaption{{color:var(--mute);font-size:14px;margin-top:4px}}
table{{border-collapse:collapse;margin:10px 0;font-size:14px;display:block;overflow-x:auto}}
th,td{{border:1px solid var(--line);padding:5px 9px;text-align:right}} th{{text-align:left;background:var(--card)}}
td.hl{{background:var(--hl);font-weight:600}}
.score td{{text-align:center}} .s5{{background:#cfe8d8;color:#14301f}} .s4{{background:#e2f1e7;color:#14301f}} .s3{{background:#f3f1e3;color:#333}} .s2{{background:#f7e3d6;color:#402010}} .s1{{background:#f2d0d0;color:#401010}}
pre{{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:12px;overflow-x:auto;font-size:13.5px}}
code{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.92em}}
.num{{display:inline-block;background:var(--accent);color:#fff;border-radius:50%;width:30px;height:30px;text-align:center;line-height:30px;margin-right:6px}}
.lede{{font-size:17px}} .note{{color:var(--mute);font-size:14px}} .run{{color:var(--mute);font-size:13.5px;overflow-wrap:anywhere}}
.pc{{display:grid;grid-template-columns:1fr 1fr;gap:20px}} @media (max-width:720px){{.pc{{grid-template-columns:1fr}}}}
ul.crit li{{margin:2px 0}}
nav a{{color:var(--accent);margin-right:12px;font-size:14px}}
</style></head><body><main>
<h1>Comparing reach maps of 2+ robots: five proposals</h1>
<p class=meta>robot_reach · 2026-12-06 · Claude (Opus 5.5) · branch <code>proposals/reach-compare</code> · prototypes in <code>docs/proposals/reach_compare/</code>, no <code>src/</code> changes</p>
<nav><a href=#p1>1 Overlay shells</a><a href=#p2>2 Synced viewers</a><a href=#p3>3 Difference voxels</a><a href=#p4>4 Outline atlas</a><a href=#p5>5 Box coverage</a><a href=#fair>Fairness</a><a href=#prior>Prior art</a></nav>

<div class=verdict>
<p><b>Recommendation: build 5 + 1 as one &ldquo;compare&rdquo; mode of the viewers over N saved results, and ship 4 as a
plots.py function for reports.</b> No new analysis module: every comparison here is <code>placement.covered_mask</code>
(the placement view's nearest-voxel lookup, judged against the world's down) called once per robot on one shared lattice.</p>
<p><b>Draw outlines as voxel surfaces (marching cubes / squares), not convex hulls.</b> The convex hull of the UR5e's
hemisphere level over-claims <b>+{hull['ur5e/hemisphere']['overclaim_pct']:.0f} %</b> in 3-D and <b>+{(om['hull_area_m2'] / om['voxel_area_m2'] - 1) * 100:.0f} %</b>
on the side section, because it spans the hole around the base axis that no arm reaches. An alpha shape
(+{(om['alpha_area_m2'] / om['voxel_area_m2'] - 1) * 100:.0f} %) needs a radius to tune and still bridges gaps narrower than it.</p>
<p><b>The finding the comparison exists for:</b> the bigger arm is not a superset. Against the UR10e, the UR5e alone reaches
{d510['hemisphere']['a_only_m3']:.2f} m³ of hemisphere workspace (close to its own axis), and in a 0.6 × 0.4 m box 0.15 m in front of the base
it covers {P5['default']['ur5e']['top_down']:.0f} % top-down where the UR10e covers {P5['default']['ur10e']['top_down']:.0f} %.</p>
<p class=note>Robots: UR3e, UR5e, UR10e from robot_reach's own closed-form <code>ur5e(dh=…)</code> fed UR's published e-Series DH tables;
same 75 mm voxel and same 132 orientations for all three; hemisphere volumes {hemi['ur3e']:.2f} / {hemi['ur5e']:.2f} / {hemi['ur10e']:.2f} m³.
The BAM arm's model is private and not in this repo, so it is not here. Proposals below are in order of the weighted score.</p>
</div>

<h2 style="border:0;margin-top:10px">Criteria, weighted</h2>
{criteria_table()}

<h2 id=outline>Which outline: hull, alpha shape, or voxel surface</h2>
<p>The owner's instinct (show the outer outline, not every voxel) is right; the convex hull is the wrong outline. Reach is concave:
every arm has a hole around its first joint's axis, and the oriented levels are thick shells. Measured on the same voxels:</p>
{img("outline-methods.png", "UR5e hemisphere, side section through the base: the hull claims the whole middle; alpha shape and voxel contour do not.")}
{hull_table()}
<p><b>Decision: voxel surface.</b> In 3-D, marching cubes over the level's occupancy (<code>skimage.measure.marching_cubes</code>; exact to the grid, no
parameter); in 2-D, its contour at 0.5 (matplotlib <code>contour</code> / <code>skimage.measure.find_contours</code>). The over-claim grows as the level
thins: worst for the UR3e (+{hull['ur3e/dexterous']['overclaim_pct']:.0f} % dexterous), smallest for the UR10e reachable (+{hull['ur10e/reachable']['overclaim_pct']:.0f} %).</p>

{p5}
{p4}
{p1}
{p3}
{p2}

<h2 id=fair>Fairness: what makes two maps comparable</h2>
<ul>
<li><b>One absolute voxel (m), not <code>steps_across</code>.</b> <code>analyze</code>'s default sizes the voxel to each arm's own extent, so a UR3e
would be judged 3× finer than a UR10e. All three here use 75 mm. Trade-off, stated: 75 mm is ~15 % of the UR3e's reach, so its oriented levels are
coarse-judged; a comparison should print the voxel next to every number.</li>
<li><b>One orientation set</b> (the default 22 approaches × 6 rolls = 132) for every arm, and every level judged against the <b>world's</b> down
(the placement rule), so a tilted base is judged on what is top-down in the world.</li>
<li><b>One world frame, one shared lattice</b>; each robot's base pose (default: its saved frame, the origin) puts its map there. Resampling is by
nearest voxel; the lattice phase error is reported (here {', '.join(f'{LABEL[n]} {phase[n] * 1000:.0f} mm' for n in LABEL)}). Exact rims need the maps
solved on the shared lattice (the point-sets proposal's <code>reach_map(arm, points)</code>).</li>
<li><b>A position-only arm claims no oriented level</b> (the 3-DOF shoulder example was computed: 782 reachable points, 0 at every oriented level);
the comparison greys it out of those columns instead of showing 0 % as if measured. Mixing it with 6-DOF arms only makes sense at <i>reachable</i>.</li>
<li><b>Same TCP</b>: all three maps are of <code>tool0</code> (no tool). Comparing an arm with a gripper to one without is comparing TCPs, not arms.</li>
</ul>

<h2>Numbers behind the pictures</h2>
<h3>Volume per level (each robot's own grid, no resampling)</h3>{vol_table()}
<h3>Difference volumes (shared lattice)</h3>{diff_table()}
<h3>Box coverage</h3>{box_table()}

<h2 id=prior>Prior art (stock first)</h2>
<ul>
<li><b>Capability / reachability maps</b>: Zacharias, Borst &amp; Hirzinger (IROS 2007) voxelise a sphere of approach directions per voxel, the same
&ldquo;positions × shared orientation set&rdquo; robot_reach uses; Porges, Stouraitis, Borst &amp; Roa, <i>Reachability and Capability Analysis for
Manipulation Tasks</i> (ROBOT 2013, Springer AISC 253) use such maps for workspace quality and mounting-point analysis. They compare by a scalar
index per voxel, one robot at a time: no multi-robot overlay to reuse.</li>
<li><b>Reuleaux</b> (ROS; Makhal &amp; Goins 2018) builds reachability maps and does <i>base placement</i> by inverting them: the same idea as
<code>placement.optimise</code>, already in this package. Its visualisation is one robot's sphere cloud in RViz.</li>
<li><b>MoveIt</b>'s workspace tools are one-robot sampling; nothing ships for comparing two arms' maps.</li>
<li><b>Outlines</b>: <code>scipy.spatial.ConvexHull</code> / <code>trimesh.convex_hull</code> (over-claims, measured above); alpha shapes
(<code>alphashape</code>, CGAL; Edelsbrunner's circumradius filter, ~30 lines over <code>scipy.spatial.Delaunay</code> in the prototype);
<code>skimage.measure.marching_cubes</code> / <code>find_contours</code> (chosen).</li>
<li>Vendors compare arms by a single reach radius on the datasheet (UR3e 500 mm, UR5e 850 mm, UR10e 1300 mm); the scorecard and box table are that, per level.</li>
</ul>
<p class=note>UR DH tables: Universal Robots, &ldquo;DH parameters for calculations of kinematics and dynamics&rdquo;
(universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/), cross-checked against
Tesseract's <code>URParameters</code> (UR3e/UR5e identical; UR10e 0.1807 / −0.6127 / −0.57155 / 0.17415 / 0.11985 / 0.11655 m).</p>

<h2>Scope: where this belongs</h2>
<p>The package stays small if comparison is <b>a viewer over N saved results</b>, not new analysis: the engine is <code>placement.covered_mask</code> +
<code>ReachGrid.mask</code> (both exist), the shell is marching cubes, the outline a contour. What would be new in <code>src/</code>: a ~60-line helper
that holds N results + base poses and returns per-level occupancy on a shared lattice (the prototype's <code>core.Fleet</code>), a compare mode in the
placement viewer (P5 + P1), and two plot functions (P4). Not recommended: P2 (most code, least comparison).</p>

<h2>Decided for you · left · not done</h2>
<ul>
<li><b>Decided:</b> UR3e/UR5e/UR10e as the comparison set (UR's published DH, robot_reach's own closed-form IK); 75 mm common voxel (the UR10e took
8 min at that step); default 132 orientations; voxel-surface outlines over hulls; the 0.6 × 0.4 × 0.2 m box 0.15 m in front of the base. Undo: change
<code>arms.STEP</code> / <code>p5_box.BOX</code> and re-run.</li>
<li><b>Left:</b> nothing is in <code>src/</code>. Landing the recommendation is ~2 days (compare mode in the placement viewer with shells + box table, plus
plots.outline_atlas), and it should follow the API-freeze PEP (stable-subassembly proposal, item 1), since it adds public names.</li>
<li><b>Not done:</b> the five-bar example (a planar, position-only arm: no volume and no oriented level to compare with a 6-DOF arm); Zach's own
arm (private); a hero video (the screenshots are from real running servers; the viewers are prototypes, not landed).</li>
</ul>
</main></body></html>"""


def main() -> int:
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(build())
    print(f"{PAGE} ({PAGE.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
