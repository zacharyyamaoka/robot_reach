#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.55.0"]
# ///
"""Record the ready-pose explorer's hero video from the REAL viewer: items getting taller (the pose rises),
stepping through the runners-up, every use case in turn, a labelled pose as a ghost, the camera's view sliding
from the rendered image to the occlusion mask, colouring by the camera.

    uv run --script docs/record_ready_hero.py --out reports/media/ready-hero
    uv run --script docs/record_ready_hero.py --use-cases ready_to_pick,camera_clear --compare named:ready_to_pick -- /abs/ready-explorer --port 0

Starts and stops its own viewer (`python -m robot_reach ready ur5e_belt --port 0`); saves stills + a .webm, then
encodes it to hero.mp4 (2.5x speed) + hero.gif, the files build_ready_report.py and site/build_site.py --features read.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def start_viewer(cmd: list[str] | None = None) -> tuple[subprocess.Popen, str]:
    cmd = cmd or [str(ROOT / ".venv/bin/python"), "-m", "robot_reach", "ready", "ur5e_belt", "--port", "0"]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 900
    while time.time() < deadline:
        line = proc.stdout.readline()
        m = re.search(r"READY (http://127\.0\.0\.1:\d+/)", line or "")
        if m:
            return proc, m.group(1)
    proc.terminate()
    raise RuntimeError("viewer never printed READY")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "reports/media/ready-hero")
    ap.add_argument("--heights", default="100,140,180,220", help="item heights (mm) the slider walks through")
    ap.add_argument("--base-height", type=int, default=60, help="the item height (mm) to return to after the walk")
    ap.add_argument("--no-steps", action="store_true", help="skip stepping through the ranks (slow models)")
    ap.add_argument("--settle-ms", type=int, default=1100, help="wait after each change (a slow arm model needs more)")
    ap.add_argument("--use-cases", default="rest,ready", help="the use cases to show in turn (the 'Use case' dropdown's options)")
    ap.add_argument("--compare", default="", help="a labelled pose to show as the ghost ('Compare with'), after the use cases")
    ap.add_argument("--render-ms", type=int, default=6000, help="wait for the camera view's render (a heavy arm: longer)")
    ap.add_argument("cmd", nargs="*", help="the viewer's launch command (default: python -m robot_reach ready ur5e_belt --port 0)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("*.webm"):  # WHY: the encode below takes the one video this run records
        old.unlink()
    proc, url = start_viewer(a.cmd or None)
    heights = [int(h) for h in a.heights.split(",") if h]
    w = a.settle_ms
    log = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=["--enable-webgl", "--enable-unsafe-swiftshader"])
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(a.out),
                                      record_video_size={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.set_default_timeout(180_000)  # WHY: a heavy arm model in software WebGL keeps the page busy for tens of seconds
            page.goto(url)
            page.locator("canvas").first.wait_for(state="visible", timeout=60_000)
            page.wait_for_timeout(4000)
            # WHY hide toasts: headless Chrome renders WebGL in software and viser says so; never seen on a GPU
            page.add_style_tag(content="[class*='Notification'], [class*='notification'] { display: none !important; }")

            def shot(name):
                page.screenshot(path=str(a.out / f"{name}.png"))

            def score_line():
                body = page.locator("body").inner_text()
                m = re.search(r"Score\s*([0-9.]+)", body)
                h = re.search(r"Hand x (-?\d+) · y (-?\d+) · z (-?\d+) mm", body)
                return f"score {m.group(1) if m else '?'} hand {h.groups() if h else '?'}"

            def slider(label, value, wait=900):
                target = page.get_by_text(label, exact=True).evaluate(
                    "e => (e.matches('label') ? e : e.querySelector('label'))?.htmlFor")
                box = page.locator(f'[id="{target}"]').locator("xpath=..").locator('input:not([type="hidden"])')
                box.fill(str(value))
                box.press("Enter")
                page.wait_for_timeout(wait)

            def choose(label, option, wait=1800):
                page.get_by_label(label, exact=True).click()
                page.get_by_role("option", name=option, exact=True).click()
                page.wait_for_timeout(wait)

            def button(name, wait=900):
                page.get_by_role("button", name=name, exact=True).click()
                page.wait_for_timeout(wait)

            page.wait_for_timeout(max(1500, a.render_ms))
            shot("01-ready")
            log.append(f"ready, 60 mm items: {score_line()}")
            for h in heights:
                slider("Item height (mm)", h, w)
                log.append(f"items {h} mm: {score_line()}")
            if heights:
                shot("02-tall-items")
                slider("Item height (mm)", a.base_height, w)
            for _ in range(0 if a.no_steps else 3):
                button("Next ▶", w)
            log.append(f"rank 4: {score_line()}")
            shot("03-rank4")
            for _ in range(0 if a.no_steps else 3):
                button("◀ Prev", 600)
            cases = [c for c in a.use_cases.split(",") if c]
            for k, case in enumerate(cases):
                choose("Use case", case, max(2500, 2 * w))
                log.append(f"{case}: {score_line()}")
                shot(f"04-{k}-{case}")
            if a.compare:
                choose("Compare with", a.compare, max(2500, 2 * w))
                shot("05a-compare")
                choose("Compare with", "none", 1500)
            if len(cases) > 1:
                choose("Use case", cases[-1], max(2000, 2 * w))  # end on the last use case listed (list the main one last)
            page.wait_for_timeout(a.render_ms)
            slider("Image ↔ occlusion mask", 0.0, 1200)
            page.get_by_text("The camera's view at its").first.scroll_into_view_if_needed()
            page.wait_for_timeout(800)
            shot("05b-camera-image")
            for mix in (0.5, 1.0):
                slider("Image ↔ occlusion mask", mix, 1200)
            page.get_by_text("The camera's view at its").first.scroll_into_view_if_needed()
            page.wait_for_timeout(800)
            shot("05c-camera-mask")
            slider("Image ↔ occlusion mask", 0.5, 800)
            choose("Colour by", "Out of the camera's view", 2200)
            shot("05-colour-camera")
            canvas = max(page.locator("canvas").all(), key=lambda c: (c.bounding_box() or {"width": 0})["width"])
            b = canvas.bounding_box()
            cx, cy = b["x"] + b["width"] * 0.5, b["y"] + b["height"] * 0.5
            page.mouse.move(cx + 150, cy)
            page.mouse.down()
            page.mouse.move(cx - 60, cy - 40, steps=40)
            page.mouse.up()
            page.wait_for_timeout(1500)
            shot("06-orbit")
            video = page.video.path()
            ctx.close()
            browser.close()
            log.append(f"video: {video}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    (a.out / "record.log").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    encode(a.out)
    return 0


def encode(out: Path, speed: float = 2.5) -> None:
    """The recorded .webm -> hero.mp4 (h264, `speed`x, page-load seconds trimmed) + hero.gif."""
    webm = next(out.glob("*.webm"))
    mp4, gif = out / "hero.mp4", out / "hero.gif"
    # WHY -ss 7: the first seconds are the page loading, the scene being built and software-WebGL toast
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "7", "-i", str(webm), "-vf", f"setpts=PTS/{speed},scale=1280:-2", "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", "-preset", "slow", "-movflags", "+faststart", str(mp4)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                    "fps=7,scale=720:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    str(gif)], check=True)


if __name__ == "__main__":
    sys.exit(main())
