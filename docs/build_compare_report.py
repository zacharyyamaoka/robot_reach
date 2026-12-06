"""Build the UR5e vs bam_fb_v2 reach comparison: reports/reach-ur5e-vs-bam-fb-v2-2026-12-06.html.

    uv run --project /home/bam/robot_reach --extra viz --with pycollada --with playwright==1.55.0 \
        python docs/build_compare_report.py record      # stills + hero video from the REAL viewer
    uv run --project /home/bam/robot_reach --extra viz python docs/build_compare_report.py   # the page

Every number comes from the saved results (out/<run>/result.json + reach.reach.npz); nothing is recomputed.
`record` starts `python -m robot_reach view out/ur5e out/ur5e_2f85_urdf out/bam_fb_v2_fine` (it owns that one
process group and stops it), drives it in headless Chrome with real mouse clicks, and writes the media to
reports/media/reach-compare-<DATE>/ (gitignored). The page links its media relatively, so it stays a small
text file in reports/.
"""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-12-06"
MEDIA = ROOT / "reports" / "media" / f"reach-compare-{DATE}"
PAGE = ROOT / "reports" / f"reach-ur5e-vs-bam-fb-v2-{DATE}.html"
REL = f"media/reach-compare-{DATE}"  # the page's relative path to MEDIA

# Which saved run is which column. WHY these pairs: ur5e and bam_fb_v2 (coarse) share the 132-orientation set and a
# ~12-voxel-across grid, so their counts compare; the *_fine runs are the 66 mm grids (the UR5e fine one has only 48
# orientations, so its top-down / hemisphere / dexterous are judged on a coarser angle set: shown, not compared).
RUNS = {
    "ur5e": "UR5e (closed form, tool0)",
    "ur5e_urdf_fine": "UR5e (URDF, fine 63 mm, 48 orient.)",
    "ur5e_2f85_urdf": "UR5e + 2F-85 claw (URDF, 48 orient.)",
    "bam_fb_v2": "bam_fb_v2 (coarse 121 mm)",
    "bam_fb_v2_fine": "bam_fb_v2 (fine 66 mm)",
}
LEVELS = {3: "reachable", 4: "top-down", 5: "hemisphere", 6: "dexterous"}
LEVEL_RGB = {0: (0.85, 0.86, 0.88), 3: (0.27, 0.0, 0.33), 4: (0.19, 0.41, 0.56), 5: (0.21, 0.72, 0.47), 6: (0.99, 0.91, 0.14)}
VIEW = ["out/ur5e", "out/ur5e_2f85_urdf", "out/bam_fb_v2_fine"]
VIEW_CMD = {
    "UR5e (closed form)": "uv run --project /home/bam/robot_reach --extra viz python -m robot_reach view /home/bam/robot_reach/out/ur5e",
    "UR5e + 2F-85 (URDF meshes)": "uv run --project /home/bam/robot_reach --extra viz --with pycollada python -m robot_reach view /home/bam/robot_reach/out/ur5e_2f85_urdf",
    "bam_fb_v2 (fine)": "uv run --project /home/bam/robot_reach --extra viz python -m robot_reach view /home/bam/robot_reach/out/bam_fb_v2_fine",
    "All three in one viewer (Arm drop-down)": "uv run --project /home/bam/robot_reach --extra viz --with pycollada python -m robot_reach view /home/bam/robot_reach/out/ur5e /home/bam/robot_reach/out/ur5e_2f85_urdf /home/bam/robot_reach/out/bam_fb_v2_fine",
}


# Next ▶ latency, measured 2026-12-06 (click -> the "k / N" counter answers; median of 3-4 steps at one point each, headless Chrome 1440x900;
# bam_fb_v2_fine at (-0.284, +0.184, -0.654) m, ur5e_2f85_urdf at (+0.118, -0.828, -0.426) m). Hard-coded: a one-off measurement, not
# recomputed by build().
LATENCY_NOTE = """<p class=small><b>Next ▶ latency.</b> The recording runs headless Chrome on <b>software WebGL</b> (SwiftShader), which is
where bam_fb_v2's ~5 s per Next ▶ came from (2026-12-06): each frame of its 832k-triangle full-CAD drawing took 1.3-1.6 s to render, and each
Next posed the arm 7 times (the Jog sliders each redrew it). Now the arm draws cad2robot's <b>light</b> tier of the same CAD (29 meshes, 268k
triangles; every light vertex on the full drawing) and is posed once per Next: <b>bam_fb_v2 3.4-5.5 s → 0.65-0.93 s</b> (UR5e + 2F-85:
0.33-0.40 s), one 2 kB websocket message instead of 6-13. On a GPU (RTX 4080, the same headless Chrome) Next ▶ answers in 0.08-0.10 s and
holds 60 fps for both arms, before and after.</p>"""

# =========================================================================== record (the real viewer)
def record() -> int:
    from playwright.sync_api import sync_playwright

    MEDIA.mkdir(parents=True, exist_ok=True)
    raw = MEDIA / "raw"
    shutil.rmtree(raw, ignore_errors=True)
    # WHY taskset 2-5,16,17: the robot loop may be live on this host (CLAUDE.md).
    proc = subprocess.Popen(["taskset", "-c", "2-5,16,17", sys.executable, "-m", "robot_reach", "view", *VIEW, "--port", "0"],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    log: list[str] = [f"viewer pid {proc.pid}: {' '.join(VIEW)}"]
    try:
        url = None
        deadline = time.time() + 300
        while time.time() < deadline and url is None:
            m = re.search(r"READY (http://127\.0\.0\.1:\d+/)", proc.stdout.readline() or "")
            url = m and m.group(1)
        if not url:
            raise RuntimeError("viewer never printed READY")
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=["--enable-webgl", "--enable-unsafe-swiftshader"])
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(raw),
                                      record_video_size={"width": 1440, "height": 900})
            page = ctx.new_page()
            t0 = time.time()
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.on("console", lambda m: m.type == "error" and errors.append(f"console: {m.text}"))
            page.goto(url)
            page.locator("canvas").first.wait_for(state="visible", timeout=60_000)
            page.wait_for_timeout(5000)
            # WHY hide toasts: headless Chrome renders WebGL in software and viser says so in a toast (not part of the app).
            page.add_style_tag(content="[class*='Notification'], [class*='notification'] { display: none !important; }")
            canvas = max(page.locator("canvas").all(), key=lambda c: (c.bounding_box() or {"width": 0})["width"])
            box = canvas.bounding_box()
            cx, cy = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5
            text = lambda: page.locator("body").inner_text()  # noqa: E731

            def shot(name):
                page.screenshot(path=str(MEDIA / f"{name}.png"))
                log.append(f"shot {name}")

            def choose(label, option, wait=6000):
                page.get_by_label(label, exact=True).click()
                page.get_by_role("option", name=option, exact=True).click()
                page.wait_for_timeout(wait)

            def view_cube(face):
                # the house ViewCube (top right of the canvas): its TOP face, then Home to come back
                if face == "top":
                    page.mouse.click(1016, 52)
                else:
                    page.mouse.click(920, 33)
                page.wait_for_timeout(2500)

            def legend(level, on):
                row = page.get_by_label(re.compile(rf"^{level} ·"))
                if row.count() and row.first.is_checked() != on:
                    row.first.click()
                    page.mouse.move(cx, cy)  # WHY: off the legend, so its tooltip is not in the shot
                    page.wait_for_timeout(1500)

            clips: list[tuple[float, float, str]] = []  # (start, end, what) in video seconds: the hero is cut from these

            def counter():
                m = re.search(r"(\d+) / (\d+)", text())
                return m.group(0) if m else None

            def settle(before, timeout=60.0):
                """Wait until the selected-point counter differs from `before` (the viewer answered), return the time."""
                end = time.time() + timeout
                while time.time() < end and counter() == before:
                    page.wait_for_timeout(150)
                page.wait_for_timeout(700)
                return time.time() - t0

            def clip(start, end, what, lead=1.6):
                # WHY cap the lead: a slow answer (software WebGL) would otherwise fill the hero with waiting
                clips.append((max(start - 0.4, end - lead - 0.7), end, what))

            def click_voxel(offsets):
                for dx, dy in offsets:
                    before = counter()
                    page.mouse.move(cx + dx, cy + dy, steps=12)
                    page.wait_for_timeout(300)
                    t = time.time() - t0
                    page.mouse.down()
                    page.mouse.up()
                    done = settle(before, 20)
                    if counter() and counter() != before:
                        clip(t - 0.6, done, "click a voxel")
                        log.append(f"voxel click at ({dx:+.0f},{dy:+.0f}) -> solution {counter()} ({done - t:.1f} s)")
                        return True
                log.append("voxel click: no selection")
                return False

            def step(n, hero=True):
                for _ in range(n):
                    before = counter()
                    t = time.time() - t0
                    page.get_by_role("button", name="Next ▶", exact=True).click()
                    done = settle(before)
                    if hero:
                        clip(t, done, "Next ▶")
                    log.append(f"Next ▶ -> {counter()} ({done - t:.1f} s)")

            def zoom(delta):
                page.mouse.move(cx, cy)
                t = time.time() - t0
                for _ in range(4):
                    page.mouse.wheel(0, delta / 4)
                    page.wait_for_timeout(120)
                page.wait_for_timeout(1200)
                clip(t, time.time() - t0, "zoom")

            def selected_panel():
                # scroll the side panel so "Selected point" (its solution text) is on screen
                loc = page.get_by_text("Selected point", exact=True)
                if loc.count():
                    loc.first.scroll_into_view_if_needed()
                    page.wait_for_timeout(500)

            def top_panel():
                page.get_by_label("Arm", exact=True).scroll_into_view_if_needed()
                page.wait_for_timeout(400)

            for arm, tag, offsets in (("ur5e", "ur5e", ((0, 0), (-40, 30), (40, -30), (0, 60))),
                                      ("ur5e_2f85_urdf", "ur5e-2f85", ((0, 0), (-40, 30), (40, -30), (0, 60))),
                                      ("bam_fb_v2_fine", "fb", ((0, 0), (-60, 0), (60, 20), (0, 40), (-120, -40)))):
                if arm != "ur5e":
                    top_panel()
                    t = time.time() - t0
                    choose("Arm", arm)
                    clip(t, time.time() - t0, "switch arm", lead=2.2)
                if arm != "ur5e_2f85_urdf":
                    shot(f"{tag}-01-workspace")
                    view_cube("top")
                    shot(f"{tag}-02-top")
                    legend("reachable", False)
                    shot(f"{tag}-03-top-topdown-only")
                    legend("reachable", True)
                    view_cube("home")
                if click_voxel(offsets):
                    zoom(-500)
                    selected_panel()
                    shot(f"{tag}-04-clicked")
                    step(2)
                    shot(f"{tag}-05-next")
                    # orbit a little so the posed arm reads in 3-D
                    t = time.time() - t0
                    page.mouse.move(cx + 150, cy + 150)
                    page.mouse.down()
                    page.mouse.move(cx + 60, cy + 130, steps=25)
                    page.mouse.up()
                    page.wait_for_timeout(1500)
                    step(1, hero=False)  # stills only: the hero stays under 20 s
                    shot(f"{tag}-06-orbit")
                    page.get_by_role("button", name="Clear", exact=True).click()
                    page.wait_for_timeout(800)
                    view_cube("home")
                if arm == "ur5e":
                    clips.clear()  # WHY: the hero is the meshed arms (UR5e + 2F-85, then bam_fb_v2); the DH UR5e has stills only
            log.append("hero clips: " + ", ".join(f"{w} {a:.1f}-{b:.1f}" for a, b, w in clips))
            log.append(f"browser errors: {errors or 'none'}")
            video = Path(page.video.path())
            ctx.close()
            browser.close()
        hero(video, clips)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(proc.pid, signal.SIGKILL)
        log.append(f"viewer stopped (rc {proc.returncode})")
        (MEDIA / "record.log").write_text("\n".join(log) + "\n")
        print("\n".join(log))
    return 0


def hero(video: Path, clips: list[tuple[float, float, str]]) -> None:
    """Cut the primary flow out of the recorded session: every clip is around one action (1.25x) (switch arm, click
    a voxel, zoom, Next ▶, orbit), ending once the viewer has answered; only the waiting in between is cut."""
    tmp = []
    for i, (a, b, _what) in enumerate(clips):
        out = MEDIA / f"_part{i:02d}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{a:.2f}", "-to", f"{b:.2f}", "-i", str(video),
                        "-vf", "setpts=PTS/1.25,scale=1280:-2,fps=25", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", str(out)], check=True)
        tmp.append(out)
    lst = MEDIA / "_parts.txt"
    lst.write_text("".join(f"file '{t.name}'\n" for t in tmp))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart", str(MEDIA / "hero.mp4")], check=True, cwd=MEDIA)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(MEDIA / "hero.mp4"), "-vf",
                    "fps=6,scale=640:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse",
                    str(MEDIA / "hero.gif")], check=True)
    for t in (*tmp, lst):
        t.unlink()
    shutil.move(str(video), MEDIA / "session.webm")
    shutil.rmtree(video.parent, ignore_errors=True)


# =========================================================================== numbers
def stats(name: str) -> dict:
    import robot_reach as rr

    folder = ROOT / "out" / name
    doc = json.loads((folder / "result.json").read_text())
    s = doc["summary"]
    res = rr.load(folder, rebuild_arm=False)
    r = res.reach
    lv = r.levels()
    step = float(doc["config"]["step"])
    v = step ** 3
    reach = lv >= 3
    n_sol = r.n_solutions  # (P, O)
    frac_o = r.valid_mask.mean(axis=1)
    cnt = {k: int((lv >= k).sum()) for k in LEVELS}  # cumulative: a point counts toward every level it reaches
    pts = r.positions[reach]
    return {
        "name": name, "label": RUNS[name], "doc": doc, "summary": s, "step_mm": 1e3 * step, "lattice": doc["config"]["settings"]["lattice"],
        "n_orient": r.n_orientations, "positions": r.n_positions, "levels": lv, "pos": r.positions,
        "count": cnt, "volume": {k: cnt[k] * v for k in LEVELS}, "frac": {k: cnt[k] / max(1, cnt[3]) for k in LEVELS},
        "mean_orient": float(frac_o[reach].mean()) if reach.any() else 0.0,
        "mean_sol": float(n_sol[reach][n_sol[reach] > 0].mean()) if reach.any() else 0.0,
        "max_sol": int(s["reach"]["max_solutions_at_one_pose"]), "branches": int(s["reach"]["ik_branches"]),
        "extent_mm": (1e3 * pts.min(0), 1e3 * pts.max(0)) if len(pts) else None,
        "reach_r_mm": float(1e3 * np.linalg.norm(pts, axis=1).max()) if len(pts) else 0.0,
        "topdown_z_mm": (1e3 * r.positions[lv >= 4][:, 2]) if (lv >= 4).any() else np.zeros(0),
        "result": res,
    }


# =========================================================================== figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def projection_figure(runs: list[dict], path: Path) -> None:
    """Same metres, same axes: each grid column/row shows the HIGHEST level any point in it reaches (top view: over z;
    side view: over y). WHY the same limits on both: the viewer frames each arm to fill the screen, which hides that
    the UR5e's shell is ~3x bam_fb_v2's in each direction."""
    plt = _plt()
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, len(runs), figsize=(4.6 * len(runs), 8.6))
    lim = 1.05 * max(float(np.abs(r["pos"][r["levels"] >= 3]).max()) for r in runs)
    for c, r in enumerate(runs):
        lv, pos, step = r["levels"], r["pos"], r["step_mm"] / 1e3
        for row, (a, b, lab) in enumerate(((0, 1, "top view (x, y), highest level over z"), (0, 2, "side view (x, z), highest level over y"))):
            ax = axes[row, c]
            # max-projection onto the lattice: each cell = the highest level of any grid point in its column / row
            ia = np.round((pos[:, a] - pos[:, a].min()) / step).astype(int)
            ib = np.round((pos[:, b] - pos[:, b].min()) / step).astype(int)
            grid = np.zeros((ib.max() + 1, ia.max() + 1), int)
            np.maximum.at(grid, (ib, ia), lv)
            rgba = np.ones((*grid.shape, 4))
            for k, col in LEVEL_RGB.items():
                rgba[grid == k, :3] = col
            rgba[grid == 0, 3] = 0.0
            ext = (pos[:, a].min() - step / 2, pos[:, a].max() + step / 2, pos[:, b].min() - step / 2, pos[:, b].max() + step / 2)
            ax.imshow(rgba, origin="lower", extent=ext, interpolation="nearest")
            ax.plot(0, 0, "+", color="#d62828", ms=14, mew=2)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.grid(alpha=0.25)
            ax.set_xlabel("x, m")
            ax.set_ylabel("y, m" if row == 0 else "z, m")
            if row == 0:
                ax.set_title(f"{r['label']}\n{r['count'][3]:,} reachable · {r['count'][4]:,} top-down · step {r['step_mm']:.0f} mm", fontsize=9.5)
            ax.text(0.02, 0.98, lab, transform=ax.transAxes, va="top", fontsize=8, color="#555")
    fig.legend(handles=[Patch(color=LEVEL_RGB[k], label=n) for k, n in LEVELS.items()], loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Reach at the same scale (red + = the arm's base frame origin)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)


def levels_bar_figure(runs: list[dict], path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    names = [r["label"] for r in runs]
    y = np.arange(len(runs))
    left = np.zeros(len(runs))
    for k, n in LEVELS.items():  # stacked by highest level
        w = np.array([r["volume"][k] - (r["volume"][k + 1] if k < 6 else 0) for r in runs])
        ax[0].barh(y, w, left=left, color=LEVEL_RGB[k], label=n, height=0.6)
        left += w
    ax[0].set_yticks(y, names, fontsize=8)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("m³ (points × voxel³, by highest level)")
    ax[0].legend(fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax[0].set_title("How much space, and how good", fontsize=9.5)
    for k, n in LEVELS.items():
        ax[1].plot([100 * r["frac"][k] for r in runs], y, "o", color=LEVEL_RGB[k], label=n, ms=8)
    ax[1].set_yticks(y, [""] * len(runs))
    ax[1].invert_yaxis()
    ax[1].set_xlim(-3, 103)
    ax[1].set_xlabel("% of the reachable points that are at least this level")
    ax[1].grid(alpha=0.3, axis="x")
    ax[1].set_title("Grid-independent: share of the reach", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)


def joint_map_figures(name: str) -> list[Path]:
    """Render the joint-map figures from the run's saved joint maps with robot_reach.plots, into the media folder.
    WHY not copy out/<run>/figures: that folder keeps figures from older runs (out/ur5e has two stale slices with
    collision bands its current result.json does not have); rendering from joint_maps.npz matches the table."""
    import robot_reach as rr
    from robot_reach.plots import save_figures

    dst = MEDIA / "figures" / name
    shutil.rmtree(dst, ignore_errors=True)
    return sorted(save_figures(rr.load(ROOT / "out" / name, rebuild_arm=False), dst))


# =========================================================================== page
def esc(s) -> str:
    return html.escape(str(s))


def img(name: str, cap: str, cls: str = "") -> str:
    p = MEDIA / name
    if not p.exists():
        return f"<figure class='{cls}'><div class=missing>missing: {esc(name)}</div><figcaption>{esc(cap)}</figcaption></figure>"
    return f"<figure class='{cls}'><a href='{REL}/{name}'><img src='{REL}/{name}' loading=lazy alt='{esc(cap)}'></a><figcaption>{cap}</figcaption></figure>"


def numbers_table(runs: list[dict]) -> str:
    head = "".join(f"<th>{esc(r['label'])}</th>" for r in runs)

    def row(label, fn, cls="n"):
        return f"<tr><td>{label}</td>" + "".join(f"<td class={cls}>{fn(r)}</td>" for r in runs) + "</tr>"

    def codes(r):
        bc = r["summary"]["reach"]["branch_codes"]
        tot = sum(bc.values())
        return "<br>".join(f"{esc(k.replace('_', ' ').lower())} {100 * v / tot:.1f} %" for k, v in sorted(bc.items(), key=lambda kv: -kv[1]))

    def jmaps(r):
        return "<br>".join(f"{esc(m['axes'][0])} × {esc(m['axes'][1])} {esc(m['mode'])}: {100 * m['ok_fraction']:.0f} % OK"
                           for m in r["summary"]["joint_maps"])

    def ext(r):
        if r["extent_mm"] is None:
            return "–"
        lo, hi = r["extent_mm"]
        return "<br>".join(f"{a} {lo[i]:+.0f} … {hi[i]:+.0f}" for i, a in enumerate("xyz"))

    def tz(r):
        z = r["topdown_z_mm"]
        return "–" if not len(z) else f"{z.min():+.0f} … {z.max():+.0f}"

    rows = [
        row("grid", lambda r: f"{r['lattice'][0]}×{r['lattice'][1]}×{r['lattice'][2]} lattice → {r['positions']:,} pts<br>voxel {r['step_mm']:.0f} mm"),
        row("orientations per point", lambda r: f"{r['n_orient']}"),
        row("IK branches tried per pose", lambda r: f"{r['branches']}"),
        *(row(f"<b>{n}</b> points (≥ this level)", lambda r, k=k: f"{r['count'][k]:,}") for k, n in LEVELS.items()),
        *(row(f"{n} volume", lambda r, k=k: f"{r['volume'][k]:.3f} m³") for k, n in LEVELS.items()),
        *(row(f"{n}, % of reach", lambda r, k=k: f"{100 * r['frac'][k]:.1f} %") for k, n in list(LEVELS.items())[1:]),
        row("orientations that work at a reachable point (mean)", lambda r: f"{100 * r['mean_orient']:.1f} %"),
        row("IK solutions per working pose (mean / max)", lambda r: f"{r['mean_sol']:.2f} / {r['max_sol']}"),
        row("farthest reachable point from the base origin", lambda r: f"{r['reach_r_mm']:.0f} mm"),
        row("reachable box (base frame), mm", ext),
        row("top-down points' height z, mm", tz),
        row("IK targets → working solutions", lambda r: f"{r['summary']['reach']['targets']:,} → {r['summary']['reach']['ok_solutions']:,}"),
        row("every IK branch's code", codes),
        row("FK samples OK", lambda r: f"{100 * r['summary']['fk_sample_codes'].get('OK', 0) / r['summary']['fk_samples']:.0f} % of {r['summary']['fk_samples']:,}"),
        row("joint maps", jmaps),
        row("time: FK cloud / reach map / joint maps", lambda r: " / ".join(f"{r['summary']['timings_s'][k]:.0f} s" for k in ("fk_cloud", "reach_map", "joint_maps"))),
    ]
    return f"<div class=scroll><table class=nums><tr><th></th>{head}</tr>{''.join(rows)}</table></div>"


def build() -> int:
    MEDIA.mkdir(parents=True, exist_ok=True)
    runs = [stats(n) for n in RUNS if (ROOT / "out" / n / "result.json").exists()]
    by = {r["name"]: r for r in runs}
    u, f, fc, uf = by["ur5e"], by["bam_fb_v2_fine"], by["bam_fb_v2"], by["ur5e_urdf_fine"]
    projection_figure([u, f], MEDIA / "projection-ur5e-vs-fb.png")
    levels_bar_figure(runs, MEDIA / "levels.png")
    jm = {n: joint_map_figures(n) for n in ("ur5e", "bam_fb_v2_fine")}
    ratio = u["volume"][3] / f["volume"][3]
    fb_td = f["topdown_z_mm"]
    hero_ok = (MEDIA / "hero.mp4").exists()
    log = (MEDIA / "record.log").read_text() if (MEDIA / "record.log").exists() else "(not recorded)"

    verdict = f"""
<div class=verdict>
<p><b>UR5e: a ball ~2 m across, {100 * u['frac'][6]:.0f} % of it dexterous. bam_fb_v2: a lobe ~{ratio:.0f}× smaller in volume, where a point works for about 1 in {1 / f['mean_orient']:.0f} approach/roll combinations — {f['count'][4]} top-down points, no hemisphere, no dexterous.</b></p>
<ul>
<li><b>UR5e</b> (closed form, tool0, {u['n_orient']} orientations, {u['step_mm']:.0f} mm voxels): {u['count'][3]:,} reachable points ≈ <b>{u['volume'][3]:.2f} m³</b>, out to {u['reach_r_mm']:.0f} mm.
{100 * u['frac'][4]:.0f} % of it is top-down (straight down at every yaw), {100 * u['frac'][5]:.0f} % hemisphere, {100 * u['frac'][6]:.0f} % <b>dexterous</b> (all 132 orientations). Up to 8 IK solutions per pose.</li>
<li><b>bam_fb_v2</b> (fine, {f['n_orient']} orientations, {f['step_mm']:.0f} mm voxels): {f['count'][3]:,} reachable points ≈ <b>{f['volume'][3]:.2f} m³</b> (≈ {ratio:.0f}× less than the UR5e), mostly below and beside its base.
Only <b>{f['count'][4]} points are top-down</b> ({100 * f['frac'][4]:.1f} %; a {f['count'][4] * f['step_mm'] ** 3 / 1e9 * 1e3:.0f}-litre pocket at z {fb_td.min():+.0f} … {fb_td.max():+.0f} mm), <b>no hemisphere, no dexterous</b> point.
A reachable point works for {100 * f['mean_orient']:.1f} % of the orientations on average (UR5e {100 * u['mean_orient']:.0f} %), with at most 2 IK solutions (of 32 tried).</li>
</ul>
<p class=small><b>Qualifications.</b> Both maps are judged on the same 132-orientation set (22 approaches × 6 rolls), but on different grids:
the UR5e's saved 132-orientation run is coarse (13×13×13, {u['step_mm']:.0f} mm), bam_fb_v2's is fine (23×20×20, {f['step_mm']:.0f} mm), so
compare volumes and percentages, not point counts. The coarse bam_fb_v2 run ({fc['step_mm']:.0f} mm) gives {fc['volume'][3]:.2f} m³ and the fine UR5e URDF run
({uf['step_mm']:.0f} mm, 48 orientations) {uf['volume'][3]:.2f} m³ — the volumes hold across grids to within ~{100 * abs(fc['volume'][3] / f['volume'][3] - 1):.0f} %.
"Top-down" for bam_fb_v2 means at every one of 6 yaws; its claw is a two-finger grasp, so a pick at the yaw it can is a
weaker, more useful test (the placement report's "top down, any roll" kind). The UR5e here is the bare flange (tool0); with the
2F-85 claw (URDF) the shell grows by the claw's length. bam_fb_v2's limits are the pan planner's RepickLimits (joint table, wrist
stops less margins, wrist self-collision rules), so its map is what the planner will accept, not what the motors could do.</p>
</div>"""

    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>UR5e vs bam_fb_v2 reach</title><style>
:root{{--bg:#fff;--fg:#1d2026;--mute:#5d6470;--line:#e3e6ea;--card:#f6f7f9;--ok:#2e8c54}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#16181c;--fg:#e8eaed;--mute:#9aa1ab;--line:#2d3138;--card:#1f2227}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1180px;margin:0 auto;padding:24px 16px}}
h1{{font-size:26px;margin:0 0 4px}} h2{{margin-top:36px;border-top:1px solid var(--line);padding-top:18px}}
.small,figcaption{{color:var(--mute);font-size:13px}} video,img{{max-width:100%;border-radius:8px;border:1px solid var(--line);display:block}}
figure{{margin:0}} .pair{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:10px 0}} @media (max-width:760px){{.pair{{grid-template-columns:1fr}}}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;font-size:13px;margin:6px 0}} td,th{{border-bottom:1px solid var(--line);padding:4px 10px;text-align:left;vertical-align:top}}
td.n{{font-variant-numeric:tabular-nums}} th{{font-size:12px}}
.verdict{{background:var(--card);border-left:4px solid var(--ok);padding:12px 16px;border-radius:6px}} code,pre{{background:var(--card);border-radius:4px}}
code{{padding:1px 4px}} pre{{padding:8px 10px;overflow-x:auto;font-size:12.5px;white-space:pre}} .missing{{padding:40px;background:var(--card);text-align:center}}
.colhead{{font-weight:600;margin:4px 0}}
</style></head><body>
<h1>Reach: UR5e vs BAM five-bar (bam_fb_v2)</h1>
<p class=small>robot_reach · saved results in <code>/home/bam/robot_reach/out/</code> (nothing recomputed for this page) · {DATE} ·
built by <code>docs/build_compare_report.py</code></p>
{verdict}

<h2>Hero: the real viewer, click a voxel, step its IK solutions</h2>
{f'''<video src="{REL}/hero.mp4" autoplay muted loop playsinline controls poster="{REL}/ur5e-2f85-04-clicked.png"></video>''' if hero_ok else '<div class=missing>hero not recorded</div>'}
<figcaption>Recorded headless from <code>python -m robot_reach view out/ur5e out/ur5e_2f85_urdf out/bam_fb_v2_fine</code> with real mouse clicks; each action shown at 1.25× speed, only the waiting between actions cut:
UR5e + 2F-85 — click a voxel, the arm poses there, Next ▶ steps its IK solutions; then the Arm drop-down switches to bam_fb_v2 (its CAD meshes, light tier) and the same.
<a href="{REL}/hero.gif">GIF fallback</a> · <a href="{REL}/session.webm">the whole uncut session</a></figcaption>

<h2>The two workspaces in the viewer</h2>
<p class=small>Each arm framed by the viewer's Home (it fits each arm's workspace to the screen, so the two are <i>not</i> at the same scale — the same-scale
picture is the next section). Colour = workspace level (viridis: dark purple reachable → blue top-down → green hemisphere → yellow dexterous).</p>
<div class=pair><div><div class=colhead>UR5e</div>{img('ur5e-01-workspace.png', 'Home view: a ball of voxels; the outer shell is only reachable, the inside top-down / hemisphere / dexterous (the yellow core).')}</div>
<div><div class=colhead>bam_fb_v2</div>{img('fb-01-workspace.png', 'Home view: one colour — almost every voxel is only reachable. The lobe sits mostly below base_link.')}</div></div>
<div class=pair><div>{img('ur5e-02-top.png', 'Top view (ViewCube TOP): a round footprint, ~1.9 m across.')}</div>
<div>{img('fb-02-top.png', 'Top view: a lobe to one side of the base (J1 pans −90…0°), at the same Home camera rig but a smaller workspace.')}</div></div>
<div class=pair><div>{img('ur5e-03-top-topdown-only.png', 'Top view, legend row “reachable” unticked: what is left is top-down or better — most of the ball.')}</div>
<div>{img('fb-03-top-topdown-only.png', 'Top view, “reachable” unticked: the 30 top-down voxels are all that is left.')}</div></div>

<h2>Same scale</h2>
{img('projection-ur5e-vs-fb.png', 'Every grid point drawn at its highest level, the UR5e (132-orientation run) and bam_fb_v2 (fine) on the same metre axes.')}
{img('levels.png', 'Left: volume by highest level for every saved run. Right: the share of each run’s reach at each level, which does not depend on the voxel size.')}

<h2>A clicked voxel, arm posed there</h2>
<div class=pair><div><div class=colhead>UR5e + 2F-85 (URDF meshes)</div>{img('ur5e-2f85-04-clicked.png', 'A click on a voxel: the arm poses at solution 1; the panel names its IK configuration.')}</div>
<div><div class=colhead>bam_fb_v2</div>{img('fb-04-clicked.png', 'The same on bam_fb_v2: its CAD meshes, claw at the voxel.')}</div></div>
<div class=pair><div>{img('ur5e-2f85-06-orbit.png', 'After Next ▶ ×3 and an orbit: solution 4, another IK configuration for the same point.')}</div>
<div>{img('fb-06-orbit.png', 'After Next ▶ ×3 and an orbit: solution 4 of 20 at this point.')}</div></div>
<div class=pair><div>{img('ur5e-04-clicked.png', 'The closed-form UR5e (DH, no meshes): the skeleton at a clicked voxel.')}</div>
<div>{img('ur5e-05-next.png', 'Closed-form UR5e after Next ▶ ×2: solution 3 of 816 at this dexterous point.')}</div></div>

<h2>Numbers</h2>
<p class=small>From each run's <code>result.json</code> summary and <code>reach.reach.npz</code>. Level counts are cumulative (a dexterous point is also hemisphere,
top-down and reachable); volume = points × voxel³. The comparable pair is the first column and the last one (same 132 orientations); the others are
there to show how the numbers move with the grid and the orientation set.</p>
{numbers_table(runs)}

<h2>Joint maps</h2>
<p class=small>The 2-joint picture of each arm's shoulder pair: <b>slice</b> = the other joints at home, <b>sweep</b> = each cell over 48 postures of the others.
bam_fb_v2's pair is the five-bar (J2, C1): about {100 * f['summary']['joint_maps'][0]['ok_fraction']:.0f} % of its square works — the rest is
outside the planner's joint table or a linkage that cannot close. The UR5e's (shoulder_lift, elbow) is {100 * u['summary']['joint_maps'][0]['ok_fraction']:.0f} % OK; its failures are only singular rows.</p>
<div class=grid>{''.join(img(str(p.relative_to(MEDIA)), f"{n}: {p.stem.replace('_', ' ')}") for n, ps in jm.items() for p in ps)}</div>

<h2>Open it yourself</h2>
{''.join(f'<p class=small>{esc(k)}</p><pre>{esc(v)}</pre>' for k, v in VIEW_CMD.items())}
<p class=small>Click a voxel, then Next ▶ / ◀ Prev steps its IK solutions; Colour by, the legend rows and Cut change what you see.</p>

<h2>How the media were made</h2>
{LATENCY_NOTE}
<div class=pair><div>{img('closeup-old.png', 'Before: the full CAD drawing (57 meshes, 832k triangles), bam_fb_v2_fine solution 3 at (-0.284, +0.184, -0.654) m, GPU.')}</div>
<div>{img('closeup-new.png', 'After: the light tier (29 meshes, 268k triangles), same solution and camera.')}</div></div>
<pre>{esc(log)}</pre>
</body></html>"""
    PAGE.write_text(page)
    print(f"{PAGE} {PAGE.stat().st_size / 1e3:.0f} kB")
    return 0


if __name__ == "__main__":
    sys.exit(record() if sys.argv[1:] == ["record"] else build())
