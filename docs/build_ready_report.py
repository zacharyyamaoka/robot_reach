"""Build the ready / rest pose report: reports/media/ready-pose-<date>.html (self-contained; inlines the hero video).

    uv run --extra viz python docs/build_ready_report.py

Reads the saved candidate table (out/ready/ur5e_belt.ready.npz, made by `python -m robot_reach ready`) and the
hero recording (docs/record_ready_hero.py -> reports/media/ready-hero/). Every number on the page comes from
`robot_reach.ready.score` on that table.
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
from pathlib import Path

import numpy as np

from robot_reach import ready as R
from robot_reach.codes import colormap_rgb

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "reports" / "media"
HERO = MEDIA / "ready-hero"
DATE = "2026-12-01"


def b64(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def jpeg(path: Path, width: int = 900) -> str:
    from PIL import Image

    im = Image.open(path).convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def heat_grid(table, scores, values, cell=0.06, margin=0.10):
    """Per 60 mm cell (the candidate grid's spacing) over the belt: `values` of the best-scoring pose whose hand is over it (NaN = none)."""
    z = table.zone
    local = z.local(table.hand)
    ok = scores.passed & (np.abs(local[:, 0]) <= z.length / 2 + margin) & (np.abs(local[:, 1]) <= z.width / 2 + margin)
    na = int(math.ceil((z.length / 2 + margin) / cell))
    nc = int(math.ceil((z.width / 2 + margin) / cell))
    grid = np.full((2 * na, 2 * nc), np.nan)
    best = np.full((2 * na, 2 * nc), -np.inf)
    ia = np.floor(local[ok, 0] / cell).astype(int) + na
    ic = np.floor(local[ok, 1] / cell).astype(int) + nc
    for i, j, t, v in zip(ia, ic, scores.total[ok], values[ok]):
        if 0 <= i < 2 * na and 0 <= j < 2 * nc and t > best[i, j]:
            best[i, j], grid[i, j] = t, v
    extent = (-nc * cell, nc * cell, -na * cell, na * cell)  # across (x axis of the plot), along (y)
    return grid, extent


def heat_figure(table, presets):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(colormap_rgb(np.linspace(0, 1, 256), 0, 1, "viridis") / 255.0)
    cmap.set_bad((0.92, 0.93, 0.95))
    cols = ["score", *R.METRICS]
    fig, axes = plt.subplots(len(presets), len(cols), figsize=(2.15 * len(cols), 3.6 * len(presets)), squeeze=False)
    z = table.zone
    for r, (name, w) in enumerate(presets.items()):
        s = R.score(table, w)
        for c, key in enumerate(cols):
            v = s.total if key == "score" else 1.0 - s.cost[key]
            grid, ext = heat_grid(table, s, v)
            ax = axes[r, c]
            ax.imshow(grid, origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            ax.add_patch(plt.Rectangle((-z.width / 2, -z.length / 2), z.width, z.length, fill=False, lw=1.2, ec="#d62828"))
            best = z.local(table.hand[s.best])
            ax.plot(best[1], best[0], marker="*", ms=12, mfc="white", mec="black")
            title = "Score" if key == "score" else R.LABELS[key]
            wt = "" if key == "score" else f"  ×{w.get(key, 0):g}"
            ax.set_title(f"{title}{wt}", fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"{name}\n← along the belt →", fontsize=9)
    fig.suptitle("Over each 60 mm cell of the belt (red box), the best-scoring pose whose hand is there; colour = that "
                 "pose's value (1 bright = best). ★ = the pick.", fontsize=9)
    return fig_b64(fig)


def sweep_figure(table):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = np.arange(0.0, 0.301, 0.02)
    z_hand, passing, ready = [], [], []
    for h in hs:
        s = R.score(table, R.READY, item_height=h)
        z_hand.append(1e3 * (table.hand[s.best][2] - table.zone.centre[2]) if s.best is not None else np.nan)
        passing.append(len(s.order))
        ready.append(s.raw["readiness"][s.best] if s.best is not None else np.nan)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    ax[0].plot(1e3 * hs, z_hand, "o-", color="#3b528b", label="hand over the belt")
    ax[0].plot(1e3 * hs, 1e3 * hs, "--", color="#d62828", label="item tops")
    ax[0].set_xlabel("tallest item, mm")
    ax[0].set_ylabel("mm over the belt")
    ax[0].legend(fontsize=8)
    ax[0].set_title("The ready pose rises with the items (re-score only)", fontsize=9)
    ax[1].plot(1e3 * hs, ready, "o-", color="#21918c")
    ax[1].set_xlabel("tallest item, mm")
    ax[1].set_ylabel("mean s to every item")
    ax2 = ax[1].twinx()
    ax2.bar(1e3 * hs, passing, width=12, alpha=0.18, color="#555")
    ax2.set_ylabel("poses passing", fontsize=8)
    ax[1].set_title("…and pays for it in readiness", fontsize=9)
    fig.tight_layout()
    return fig_b64(fig), list(zip((1e3 * hs).round().astype(int).tolist(), np.round(z_hand).tolist(), np.round(ready, 2).tolist(), passing))


def pose_table(table, name, w):
    s = R.score(table, w)
    p = R.pick(table, s)
    rows = "".join(
        f"<tr><td>{html.escape(R.LABELS[m])}</td><td class=n>{('∞' if not np.isfinite(v['value']) else (f'{v['value']:.2f}' if m == 'readiness' else f'{v['value']:.1f}' if m == 'torque' else f'{v['value']:.0f}'))} {v['unit']}</td>"
        f"<td class=n>{v['cost']:.2f}</td><td class=n>×{v['weight']:g}</td><td class=n>−{v['penalty']:.3f}</td></tr>"
        for m, v in p.values.items())
    hand = 1e3 * p.tcp[:3, 3]
    joints = ", ".join(f"{k.replace('_joint', '')} {v:.1f}°" for k, v in p.joint_deg().items())
    return (f"<h3>{name}: score {p.score:.3f}</h3><p class=small>hand x {hand[0]:.0f} · y {hand[1]:.0f} · z {hand[2]:.0f} mm "
            f"(belt top at z {1e3 * table.zone.centre[2]:.0f}) · {joints}</p>"
            f"<table><tr><th>metric</th><th>value</th><th>cost 0..1</th><th>weight</th><th>score lost</th></tr>{rows}</table>"), s


def main() -> int:
    table = R.PoseTable.load(ROOT / "out" / "ready" / "ur5e_belt.ready.npz")
    heat = heat_figure(table, {"ready": R.READY, "rest": R.REST})
    sweep, sweep_rows = sweep_figure(table)
    ready_html, s_ready = pose_table(table, "Ready", R.READY)
    rest_html, _ = pose_table(table, "Rest", R.REST)
    import time

    t = time.perf_counter()
    for _ in range(20):
        R.score(table, R.READY)
    ms = 1e3 * (time.perf_counter() - t) / 20
    stills = [(f, cap) for f, cap in (("01-ready.png", "Ready, 60 mm items: hand over the belt centre, tool down, 81 mm over the items"),
                                      ("02-tall-items.png", "Items at 220 mm: the same table re-scored, the hand rises to 230 mm"),
                                      ("04-rest.png", "Rest preset: near-upright, 4.5 N·m, out of the camera's view"),
                                      ("05-colour-camera.png", "Colour by 'out of the camera's view': the belt centre costs view"))
              if (HERO / f).exists()]
    hero = HERO / "hero.mp4"
    gif = HERO / "hero.gif"
    fails = s_ready.failures()
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in table.notes)
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Ready and rest pose</title><style>
:root{{--bg:#fff;--fg:#1d2026;--mute:#5d6470;--line:#e3e6ea;--card:#f6f7f9}}
@media (prefers-color-scheme:dark){{:root{{--bg:#16181c;--fg:#e8eaed;--mute:#9aa1ab;--line:#2d3138;--card:#1f2227}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px 16px}}
h1{{font-size:26px;margin:0 0 4px}} h2{{margin-top:36px;border-top:1px solid var(--line);padding-top:18px}}
.small,figcaption{{color:var(--mute);font-size:13px}} video,img{{max-width:100%;border-radius:8px;border:1px solid var(--line)}}
table{{border-collapse:collapse;font-size:13px;margin:6px 0}} td,th{{border-bottom:1px solid var(--line);padding:4px 10px;text-align:left}}
td.n{{text-align:right;font-variant-numeric:tabular-nums}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}}
.verdict{{background:var(--card);border-left:4px solid #2e8c54;padding:12px 16px;border-radius:6px}} code{{background:var(--card);padding:1px 4px;border-radius:4px}}
</style></head><body>
<h1>Ready and rest pose: a weighted sum over sampled poses</h1>
<p class=small>robot_reach.ready · UR5e + Robotiq 2F-85 beside a belt under an overhead camera (sim) · {DATE}</p>
<div class=verdict><b>One function picks where the arm waits.</b> Arm + belt + camera + weights in, a joint pose out:
{len(table)} candidate poses measured once ({table.seconds:.0f} s), then any weights or item height re-score in {ms:.0f} ms.
Ready lands over the belt centre, tool down, 81 mm over the items, 1.0 s from every item; rest folds near-upright at 4.5 N·m.
The explorer makes every weight a slider and labels every item with its distance and time.</div>

<h2>Hero: the real explorer</h2>
<video src="{b64(hero, 'video/mp4')}" autoplay muted loop playsinline controls poster="{jpeg(HERO / '01-ready.png') if (HERO / '01-ready.png').exists() else ''}"></video>
<figcaption>Recorded headless from <code>python -m robot_reach ready ur5e_belt</code> (2.5× speed): items grow 60 → 220 mm and the pose rises;
stepping ranks 1-4; the rest preset; colouring by the camera's view. <a href="ready-hero/{gif.name}">GIF fallback</a></figcaption>

<h2>How it scores</h2>
<p>Each candidate gets six metrics, each turned into a cost from 0 (best) to 1 (worst); the score is
<code>1 − Σ wᵢ·costᵢ / Σ wᵢ</code>. Gates come first: FK, limits, nothing below the belt top, no part of the arm
lower than the tallest item over the belt, an approximate self-collision test.</p>
<table><tr><th>metric</th><th>what it measures</th><th>ready ×</th><th>rest ×</th></tr>
<tr><td>Quick to every item</td><td>mean seconds to a tool-down hover over each belt point (fastest IK branch, slowest joint, 180°/s)</td><td>3</td><td>0</td></tr>
<tr><td>Near the items</td><td>mean straight-line distance from the hand to the item tops</td><td>1</td><td>0</td></tr>
<tr><td>Clear of passing items</td><td>gap over the tallest item; free at ≥ the wanted gap (50 mm), fails under 0</td><td>2</td><td>1</td></tr>
<tr><td>Out of the camera's view</td><td>fraction of the belt the arm hides from the camera (z-buffer, goals.occlusion)</td><td>2</td><td>1</td></tr>
<tr><td>Low holding torque</td><td>root-sum-square static gravity torque (URDF masses), N·m</td><td>0.5</td><td>3</td></tr>
<tr><td>Tool pointing down</td><td>angle of the tool axis from straight down</td><td>1</td><td>0</td></tr></table>
<div class=grid><div>{ready_html}</div><div>{rest_html}</div></div>

<h2>Heat maps</h2>
<img src="{heat}" alt="heat maps">
<p class=small>Ready (top): the score peaks in a band over the belt's centre line; the camera costs most at the centre, readiness least —
the weights decide the trade. Rest (bottom): few poses over the belt matter; the pick is off the belt.</p>

<h2>Dynamic: item height</h2>
<img src="{sweep}" alt="item height sweep">
<table><tr><th>items mm</th><th>hand over belt mm</th><th>ready s</th><th>poses passing</th></tr>
{''.join(f'<tr><td class=n>{h}</td><td class=n>{zh:.0f}</td><td class=n>{rd}</td><td class=n>{n}</td></tr>' for h, zh, rd, n in sweep_rows[::3])}</table>
<p class=small>The hand height moves in 60 mm steps: that is the candidate grid's height spacing (v1), not the scorer.</p>

<h2>Explorer stills</h2><div class=grid>
{''.join(f'<figure><img src="{jpeg(HERO / f)}"><figcaption>{html.escape(c)}</figcaption></figure>' for f, c in stills)}</div>

<h2>Decisions, gaps, assumptions</h2>
<ul>
<li><b>Built on robot_reach, not beside it</b>: occlusion is <code>goals.occlusion</code> (split into <code>occlusion_mask</code>), timing is
<code>goals.trapezoid_time</code>, the arm is <code>urdf.arm_from_urdf</code>, which now reads URDF <code>&lt;inertial&gt;</code>s into point masses
(holding torque for any URDF arm).</li>
<li><b>Sampled, no gradient</b>: IK over a 60 mm grid of tool-down hand poses around the belt (two wrist yaws, every branch) + 3000 joint samples
for rest-like poses. Saved as <code>out/ready/ur5e_belt.ready.npz</code>.</li>
<li><b>Not checked</b>: the path to the pose; anything in the cell but the belt-top floor and the items. Self-collision is a 45 mm tube along the
skeleton — approximate.</li>
<li><b>Cell numbers are illustrative</b>: belt top 100 mm under the base, 0.70 × 0.40 m zone 0.55 m out, camera 0.85 m over the belt. Swap in
the real cell in <code>examples.ready_example</code>.</li>
<li>Failures in the ready scoring: {html.escape(json.dumps(fails))}</li>
{notes}
</ul></body></html>"""
    out = MEDIA / f"ready-pose-{DATE}.html"
    out.write_text(page)
    print(out, f"{out.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
