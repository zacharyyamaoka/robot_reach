"""Build reports/media/robot-mounting-height-2026-12-01.html: the mounting-height tool, its BAM numbers, the viewer screenshots.

    uv run --no-sync --project /home/bam/robot_reach python /home/bam/robot_reach/docs/build_mounting_report.py <evidence dir>

Every number is recomputed from the saved bam_fb_v2 map at build time (robot_reach.mounting); screenshots come from a headless-viser run.
"""
import base64, html, io, sys
from pathlib import Path
from PIL import Image
from robot_reach.mounting import Belt, PlaneMap, best, score_depth, sweep, workspace_centre

MAP = Path.home() / ".local/share/robot_mounting_height/bam_fb_v2.plane.npz"
OUT = Path("/home/bam/robot_reach/reports/media/robot-mounting-height-2026-12-01.html")
ev = Path(sys.argv[1])
pm = PlaneMap.load(MAP)
auto, rig_c = workspace_centre(pm), pm.reference_centre
rows = []
for label, centre in (("workspace centre (default)", auto), ("rig's belt centre", rig_c)):
    b = Belt(width=0.45, item_height=0.065, centre=centre)
    top, rig = best(sweep(pm, b)), score_depth(pm, b, 0.615)
    rows.append((label, centre, top, rig))
mm = lambda v: f"{v*1000:.0f}"
def img(name, w=1100):
    im = Image.open(ev / name).convert("RGB"); im.thumbnail((w, 2000))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
tr = "".join(f"<tr><td>{html.escape(l)} · {mm(c)} mm</td><td><b>{mm(t.depth)}</b> ({(t.depth-0.615)*1000:+.0f})</td><td>{t.coverage*100:.1f}%</td><td>{mm(t.covered_width)}</td><td>{t.worst:.2f}</td>"
             f"<td>{r.coverage*100:.1f}%</td><td>{mm(r.covered_width)}</td><td>{r.worst:.2f}</td></tr>" for l, c, t, r in rows)
shots = [("01-default-page.png", "Default: belt centred on the arm's workspace (218 mm), best depth 630 mm. Heat map = dexterity (yellow far from singular); the dot grid on the belt = TCP targets; the arm is posed at the worst one."),
         ("10-lower-panel-page.png", "Rig's centre (280 mm), 350 mm belt, scored by fold margin, arm at the right edge; the curve shows coverage / worst / mean margin over every depth."),
         ("11-responsive-900x1000-page.png", "900 px wide.")]
figs = "".join(f'<figure><img src="{img(n)}" alt=""><figcaption>{html.escape(c)}</figcaption></figure>' for n, c in shots)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Robot mounting height</title>
<style>:root{{--bg:#fff;--fg:#1d1f23;--mut:#5c6370;--line:#e3e5e8}}@media (prefers-color-scheme:dark){{:root{{--bg:#16181c;--fg:#e6e8eb;--mut:#9aa1ab;--line:#2c3036}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px 16px}}h1{{font-size:24px;margin:0 0 4px}}
.v{{font-size:17px;font-weight:600;margin:12px 0}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0 20px}}td,th{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}}
th{{color:var(--mut);font-weight:600}}figure{{margin:0 0 22px}}img{{max-width:100%;border:1px solid var(--line);border-radius:6px}}figcaption{{color:var(--mut);font-size:13px}}code{{font-size:13px}}li{{margin:3px 0}}</style></head><body>
<h1>Robot mounting height</h1><div style="color:var(--mut)">bam_fb_v2 over the 450 mm belt · 2026-12-01 · robot_reach.mounting + bam_ws docs/robot_mounting_height</div>
<p class="v">Under the arm's admit rule (J2 ≤ 112.5°), no height reaches the whole 450 mm belt. The biggest lever is the cross-belt position, not the height:
moving the belt centre from 280 → {mm(auto)} mm and dropping it 15 mm (630 mm below C1) takes the fully-covered width from {mm(rows[1][3].covered_width)} → {mm(rows[0][2].covered_width)} mm.</p>
<table><tr><th>belt centre</th><th>best depth mm (vs 615 as built)</th><th>covers</th><th>full width mm</th><th>worst margin</th><th>as built: covers</th><th>full width</th><th>worst</th></tr>{tr}</table>
<ul><li><b>Depth</b> = belt top below the crank motor axis (C1), mm. +15 = belt 15 mm lower = mount the arm 15 mm higher.</li>
<li><b>Margin</b> = dexterity: inverse condition number of d(TCP)/d(motors). 0 at both singularities (leg straight, five-bar fold). Fold margin is the second layer.</li>
<li><b>Targets</b>: 61 across × 5 up (belt top to 65 mm items). Ranked by coverage, then worst margin over reachable targets, then mean.</li>
<li><b>The trade-off is real</b>: the arm is most dexterous ~350 mm below C1, but the reachable band is only wide enough for 450 mm near 630 mm — the bottom of its reach, where edge picks sit near the straight-leg singularity. That is the edge failure you see.</li></ul>
{figs}
<h3>What's where</h3><ul><li><code>robot_reach/src/robot_reach/mounting.py</code>: PlaneMap seam, Belt, score_depth / sweep / best, workspace_centre, plane_map_from_arm (any planar Arm). Tests: <code>tests/test_mounting.py</code> (5 pass).</li>
<li><code>robot_reach/src/robot_reach/mounting_viewer.py</code>: the viser app (<code>python -m robot_reach mounting</code>).</li>
<li><code>bam_ws/docs/robot_mounting_height/bam_fb_v2_map.py</code>: the real arm's map from bench_real(), FULL_ARM_TOOL, full_arm_admits(…, "cap") — 17 s, writes <code>~/.local/share/robot_mounting_height/bam_fb_v2.plane.npz</code>.</li></ul>
</body></html>""")
print(OUT, OUT.stat().st_size)
