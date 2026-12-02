#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.55.0"]
# ///
"""Record the ready-pose explorer's hero video from the REAL viewer: items getting taller (the pose rises),
stepping through the runners-up, the rest preset (the arm folds up out of the way), colouring by the camera.

    uv run --script docs/record_ready_hero.py --out reports/media/ready-hero

Starts and stops its own viewer (`python -m robot_reach ready ur5e_belt --port 0`); saves stills + a .webm.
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


def start_viewer() -> tuple[subprocess.Popen, str]:
    proc = subprocess.Popen([str(ROOT / ".venv/bin/python"), "-m", "robot_reach", "ready", "ur5e_belt", "--port", "0"], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 300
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
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    proc, url = start_viewer()
    log = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=["--enable-webgl", "--enable-unsafe-swiftshader"])
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(a.out),
                                      record_video_size={"width": 1440, "height": 900})
            page = ctx.new_page()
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

            page.wait_for_timeout(1500)
            shot("01-ready")
            log.append(f"ready, 60 mm items: {score_line()}")
            for h in (100, 140, 180, 220):
                slider("Item height (mm)", h, 1100)
                log.append(f"items {h} mm: {score_line()}")
            shot("02-tall-items")
            slider("Item height (mm)", 60, 1200)
            for _ in range(3):
                button("Next ▶", 1000)
            log.append(f"rank 4: {score_line()}")
            shot("03-rank4")
            button("◀ Prev", 600)
            button("◀ Prev", 600)
            button("◀ Prev", 1000)
            choose("Preset", "rest", 2500)
            log.append(f"rest: {score_line()}")
            shot("04-rest")
            choose("Preset", "ready", 2000)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
