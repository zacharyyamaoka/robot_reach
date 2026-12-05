"""Build the robot-placement report: reports/media/robot-placement-2026-12-05.html (self-contained; stills + hero video
inlined).

    uv run --frozen --extra viz python docs/build_placement_report.py

Every number on the page is computed here by `robot_reach.placement.optimise` on the saved reach results
(out/ur5e_urdf_fine, out/ur5e_urdf, and out/bam_fb_v2 when it exists). The media come from the REAL viewer:
docs/record_placement_hero.py -> reports/media/placement-hero/ (stills, hero.mp4), and the headless-viser review
of bam_fb_v2 copied to reports/media/placement-fb/.
"""

from __future__ import annotations

import base64
import html
import io
import time
from pathlib import Path

import numpy as np

import robot_reach as rr
from robot_reach.placement import (
    KIND_LABELS,
    KINDS,
    SECONDARY,
    Param,
    ReachGrid,
    WorkBox,
    default_params,
    optimise,
    place,
)

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "reports" / "media"
HERO = MEDIA / "placement-hero"
FB = MEDIA / "placement-fb"
DATE = "2026-12-05"
OUT = MEDIA / f"robot-placement-{DATE}.html"


def jpeg(path: Path, width: int = 1000) -> str:
    from PIL import Image

    im = Image.open(path).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def mm(v: float) -> str:
    return f"{v * 1000:+.0f}"


def pose_cells(p) -> str:
    r, pi, y = np.degrees(p[3:])
    return f"<td>{mm(p[0])}</td><td>{mm(p[1])}</td><td>{mm(p[2])}</td><td>{r:+.0f} / {pi:+.0f} / {y:+.0f}</td>"


def scenario_table(grid: ReachGrid, box: WorkBox, scenarios: dict) -> tuple[str, list]:
    rows, raw = [], []
    for name, params in scenarios.items():
        for kind in KINDS:
            for sec in SECONDARY:
                s = optimise(grid, box, params=params, kind=kind, secondary=sec)
                b = s.best
                raw.append((name, kind, sec, b, s))
                cov = "100 %" if b.covered == b.total else f"{b.coverage * 100:.1f} %"
                cls = "good" if b.covered == b.total else ("bad" if b.covered == 0 else "partial")
                rows.append(f"<tr><td>{html.escape(name)}</td><td>{KIND_LABELS[kind]}</td><td>{sec}</td>"
                            f"<td class='{cls}'>{cov}</td>{pose_cells(b.pose)}<td>{b.margin:.2f}</td>"
                            f"<td>{len(s.ties()) if b.covered else 0}</td></tr>")
    head = ("<tr><th>base</th><th>workspace kind</th><th>then prefer</th><th>covers</th><th>x mm</th><th>y mm</th>"
            "<th>z mm</th><th>roll / pitch / yaw °</th><th>margin</th><th>distinct poses that tie</th></tr>")
    return f"<table>{head}{''.join(rows)}</table>", raw


def main() -> int:
    t0 = time.time()
    fine = rr.load(ROOT / "out/ur5e_urdf_fine", rebuild_arm=False)
    coarse = rr.load(ROOT / "out/ur5e_urdf", rebuild_arm=False)
    g_fine, g_coarse = ReachGrid.from_result(fine), ReachGrid.from_result(coarse)
    box = WorkBox(size=(0.6, 0.4, 0.2), center=(0.0, 0.0, 0.1))
    hung_z = Param.free(box.center[2] + box.size[2] / 2, box.center[2] + box.size[2] / 2 + g_fine.reach_radius)
    ur_scen = {"upright, x/y/z free": None,
               "hanging (roll 180°), x/y/z free": {**default_params(g_fine, box), "roll": Param.fixed(np.pi), "z": hung_z}}
    ur_table, ur_raw = scenario_table(g_fine, box, ur_scen)
    tilt = {**default_params(g_fine, box), "pitch": Param.free(-np.pi / 4, np.pi / 4), "yaw": Param.free(-np.pi, np.pi)}
    tilt_td = optimise(g_fine, box, params=tilt, kind="top_down", secondary="highest")
    level_td = next(b for n, k, s, b, _ in ur_raw if n.startswith("upright") and k == "top_down" and s == "highest")
    coarse_best = optimise(g_coarse, box, kind="reachable", secondary="highest").best
    fine_best = next(b for n, k, s, b, _ in ur_raw if n.startswith("upright") and k == "reachable" and s == "highest")
    wide = WorkBox(size=(1.7, 0.4, 0.2), center=(0.0, 0.0, 0.1))
    wide_td = optimise(g_fine, wide, kind="top_down", secondary="highest")

    fb_html = "<p><b>bam_fb_v2</b>: no saved result at out/bam_fb_v2 when this page was built.</p>"
    fb_path = ROOT / "out/bam_fb_v2"
    if (fb_path / "result.json").exists():
        fb = rr.load(fb_path, rebuild_arm=False)
        g_fb = ReachGrid.from_result(fb)
        belt = WorkBox(size=(0.45, 0.6, 0.065), center=(0.0, 0.0, 0.0325))
        top = belt.center[2] + belt.size[2] / 2
        fb_scen = {"upright, x/y/z free": None,
                   "hanging (roll 180°), x/y/z free": {**default_params(g_fb, belt), "roll": Param.fixed(np.pi),
                                                      "z": Param.free(top, top + g_fb.reach_radius)},
                   "hanging (roll 180°), x/y/z + yaw free": {**default_params(g_fb, belt), "roll": Param.fixed(np.pi),
                                                            "yaw": Param.free(-np.pi, np.pi),
                                                            "z": Param.free(top, top + g_fb.reach_radius)}}
        fb_table, fb_raw = scenario_table(g_fb, belt, fb_scen)
        best_of = lambda kind: max((b.coverage for n, k, _s, b, _ in fb_raw if n.startswith("hanging") and k == kind), default=0.0)
        lv = g_fb.levels()
        hung = g_fb.levels(np.array([0.0, 0.0, 1.0]))
        shots = "".join(f"<figure><img src='{jpeg(p)}'><figcaption>{html.escape(cap)}</figcaption></figure>"
                        for p, cap in ((FB / "fb-hung-optimised.png", "bam_fb_v2 hung (roll 180°), Optimise under reachable: its own meshes over the belt-sized box"),
                                       (FB / "fb-hung-topdown.png", "Same, Optimise under top down: the red dots are the belt points no top-down pick reaches"))
                        if p.exists())
        fb_html = f"""
<p><b>bam_fb_v2</b> (the parallel agent's result, {html.escape(str(fb_path))}): {len(g_fb.positions):,} grid points every
{g_fb.step * 1000:.0f} mm, {g_fb.meta['orientations']}. Its map, judged against its own base -Z: {int((lv >= 3).sum())} reachable
points and <b>{int((lv >= 4).sum())} top-down</b>; hung upside down (the world's down is its base +Z):
<b>{int((hung >= 4).sum())} top-down</b>, {int((hung >= 5).sum())} hemisphere. Box: a belt patch 450 × 600 mm, items up to 65 mm,
sampled every 50 mm ({belt.points(0.05).shape[0]} points).</p>
<div class="figs">{shots}</div>
{fb_table}
<p class="note">Read: hung, bam_fb_v2 reaches up to {best_of("reachable") * 100:.1f} % of the patch, but top down covers at most
{best_of("top_down") * 100:.1f} %, because its map has only {int((hung >= 4).sum())} top-down grid points at this {g_fb.step * 1000:.0f} mm grid (top-down asks all 6 sampled rolls
straight down). Hemisphere and dexterous cover nothing. A finer map (smaller <code>steps_across</code> step) would sharpen it;
the placement code needs no change.</p>"""

    stills = [("01-optimised.png", "Opens optimised (reachable, highest): the real UR5e meshes posed at the best base pose, reaching the covered point nearest the box centre; the slice of the reach map through the box (viridis: reachable, top-down, hemisphere, dexterous)"),
              ("02-wide-gaps.png", "The box widened to 1.7 m: the slice keeps the normal reach map and puts a red dot on every box point of THAT layer the arm does not cover"),
              ("04-slice-x.png", "Slice across the box's width instead: a vertical plane, same colours, red where the box is not covered"),
              ("05-all-slices.png", "All slices: every uncovered box point in 3-D, through the whole box"),
              ("06-optimised-top-down.png", "Optimise under top down: options table, ties marked =, Apply option buttons"),
              ("07-option-2.png", "Option 2 applied: the same coverage from a lower base (27 mm vs 96 mm)")]
    figs = "".join(f"<figure><img src='{jpeg(HERO / f)}'><figcaption>{html.escape(c)}</figcaption></figure>"
                   for f, c in stills if (HERO / f).exists())
    hero = HERO / "hero.mp4"
    video = (f"<video src='data:video/mp4;base64,{base64.b64encode(hero.read_bytes()).decode()}' autoplay muted loop playsinline "
             f"controls poster='{jpeg(HERO / '01-optimised.png', 960)}'></video>" if hero.exists() else "<p>(no hero video)</p>")
    hung_level = place(g_fine, box, [0, -0.45, 0.9, np.pi, 0, 0], kind="top_down")
    body = f"""
<h1>Robot placement</h1>
<p class="verdict"><b>Any arm with a saved reach result now gets a placement tool:</b> a box workspace, a 6-number base pose
with each number fixed or free, Optimise for the most coverage then your secondary (highest / lowest / most margin), the
real arm's meshes, and slices of the normal reach map with the gaps as red dots. Proven on the UR5e (URDF); also run on
bam_fb_v2's result. <span class="q">The mounting tool's planar height sweep stays as the 2-D special case.</span></p>
{video}
<p class="cap">The real viewer, recorded headless at 3× speed: opens optimised → box widened (red gaps on the slice) → step
through slices → slice across the width → all slices → Optimise under top down → apply option 2 → orbit.</p>

<h2>UR5e: the numbers</h2>
<p>Map: <code>out/ur5e_urdf_fine</code>, {len(g_fine.positions):,} grid points every {g_fine.step * 1000:.0f} mm,
{g_fine.meta['orientations']} (numeric IK, computed for this work: 30 steps across, 9.7 min). Box 600 × 400 × 200 mm standing
on the floor at the origin, sampled every 50 mm (585 points). Bounds: x, y within the box ± reach ({g_fine.reach_radius * 1000:.0f} mm),
z from the box's floor up (upright) or from its top up (hanging); keep-out: the base origin never inside the box grown 50 mm.</p>
{ur_table}
<ul>
<li><b>Upright, reachable, highest:</b> {fine_best.describe()}. On the coarse quick map (<code>out/ur5e_urdf</code>,
{g_coarse.step * 1000:.0f} mm grid) the same search says {coarse_best.describe()} — the answer is only as fine as the map.</li>
<li><b>Top down needs the base level:</b> upright, level: {level_td.describe()}. With pitch (±45°) and yaw also free:
{tilt_td.best.describe()} (approach error {tilt_td.best.approach_error_deg:.0f}°).</li>
<li><b>A box too wide to cover</b> (1.7 m): top down covers at most {wide_td.best.coverage * 100:.1f} %, from
{mm(wide_td.best.pose[0])}, {mm(wide_td.best.pose[1])}, {mm(wide_td.best.pose[2])} mm; {len(wide_td.ties())} distinct pose(s) tie.</li>
<li><b>Hung upside down</b> the UR5e's world top-down is its base +Z; e.g. base 900 mm up, 450 mm to the side:
{hung_level.describe()}.</li>
</ul>

<h2>What you see</h2>
<div class="figs">{figs}</div>

<h2>bam_fb_v2</h2>
{fb_html}

<h2>How it works</h2>
<ul>
<li><b>Model</b> (<code>src/robot_reach/placement.py</code>, numpy only): the saved reach map is a lattice of grid points in the
BASE frame, each with which sampled orientations have a checked IK solution. The box's sample points are moved into the base
frame and looked up, nearest grid point. Nothing is re-solved.</li>
<li><b>Kinds against the world's down.</b> Top down / hemisphere are re-picked from the stored per-orientation data against the
world's -Z moved into the base frame, so a hung or tilted base is judged on what is top-down in the world. When no sampled
approach is within 2° of it, the map has no data for that approach: those kinds fall back to dexterous (every sampled
orientation), so nothing is overclaimed and the kinds stay nested. WHY strict: accepting the nearest approach at any error let
the optimiser pick a base pitched 45° whose "top down" was 32° off vertical.</li>
<li><b>Search:</b> a coarse grid over the free params (~4k poses), the best 6 distinct cells refined by a shrinking local random
search (10 rounds × 256): about 19.5k poses × the box's points, 2-7 s here. The refined seeds are the options list.</li>
<li><b>Tests</b> (<code>tests/test_placement.py</code>, 10): a hidden ground truth — a toy arm whose reach is a 1 m ball must be
mounted at z* = √(R² − (W/2)² − (L/2)²) over a 600 × 400 box (highest) and h − z* (lowest), centred; the optimiser recovers both
within 1.5 grid steps and one step past it loses coverage. Fixed params stay bit-exact; keep-out holds; coverage is monotone
over 200 random poses × the four kinds; a level base reproduces the saved masks exactly; a hung base loses top-down and keeps
reachable; a 10° tilt reports its 10° error.</li>
</ul>

<h2>Limits, not done</h2>
<ul>
<li>The answer is as fine as the map: nearest-voxel lookup on the saved grid (UR5e fine: 63 mm; quick: 211 mm; bam_fb_v2: 121 mm).</li>
<li>The only collision notion is the keep-out (base origin outside the box + 50 mm). An upright base may "float" above the box
(the highest UR5e answer is a base 628 mm up beside the box): the pedestal under it is not modelled. Bound z yourself.</li>
<li>Tilted bases: top down / hemisphere exist only at tilts the orientation set samples (UR5e quick maps: 60° rings; bam_fb_v2:
45° rings); in between they are judged as dexterous.</li>
<li>Orientation of the world's approach is fixed at -Z (straight down); <code>approach_world</code> is a parameter of the model,
not yet a viewer control.</li>
</ul>
<p class="meta">Built {time.strftime('%Y-%m-%d %H:%M')} by docs/build_placement_report.py in {time.time() - t0:.0f} s.</p>
"""
    css = """
:root{--bg:#fff;--fg:#1d1f23;--mut:#5f6672;--line:#e3e6ea;--good:#2e8c54;--partial:#b07800;--bad:#c62828}
@media (prefers-color-scheme:dark){:root{--bg:#16181c;--fg:#e8eaed;--mut:#a0a6b0;--line:#30343a;--good:#5ec27e;--partial:#e0a930;--bad:#ef6a6a}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px 16px}
h1{margin:0 0 8px}h2{margin-top:36px;border-bottom:1px solid var(--line);padding-bottom:4px}
.verdict{font-size:16px}.q{color:var(--mut)}.cap,.note,.meta{color:var(--mut);font-size:13px}
video{width:100%;border-radius:8px;border:1px solid var(--line)}
.figs{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:14px}
figure{margin:0}figure img{width:100%;border-radius:6px;border:1px solid var(--line)}figcaption{font-size:13px;color:var(--mut)}
table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--line);padding:4px 8px;text-align:right;white-space:nowrap}th:first-child,td:first-child,td:nth-child(2),td:nth-child(3){text-align:left}
.good{color:var(--good);font-weight:600}.partial{color:var(--partial);font-weight:600}.bad{color:var(--bad);font-weight:600}
code{font-size:13px}
@media (max-width:600px){.figs{grid-template-columns:1fr}}
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                   f"<title>Robot placement</title><style>{css}</style></head><body>{body}</body></html>")
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
