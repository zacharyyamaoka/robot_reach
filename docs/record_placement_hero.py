#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.55.0"]
# ///
"""Record the robot-placement viewer's hero video from the REAL viewer: the optimised arm over the box, a box too
wide to cover (red gaps on the slice), stepping through the slices, every gap in 3-D, then Optimise under top down
and applying another option.

    uv run --script docs/record_placement_hero.py --out reports/media/placement-hero -- \
        uv run --frozen --extra viz --with pycollada python -m robot_reach placement out/ur5e_urdf_fine --box 0.6,0.4,0.2 --port 0

Starts and stops its own viewer; saves stills + a .webm + record.log (the status line after each step).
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


def start_viewer(cmd: list[str]) -> tuple[subprocess.Popen, str]:
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    deadline = time.time() + 900
    while time.time() < deadline:
        line = proc.stdout.readline()
        m = re.search(r"READY (http://127\.0\.0\.1:\d+/)", line or "")
        if m:
            return proc, m.group(1)
        if proc.poll() is not None:
            break
    proc.terminate()
    raise RuntimeError("viewer never printed READY")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "reports/media/placement-hero")
    ap.add_argument("--wide", type=int, default=1700, help="the too-wide box width (mm) that leaves gaps")
    ap.add_argument("cmd", nargs="+", help="the viewer's launch command (ends with --port 0)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("*.webm"):
        old.unlink()
    proc, url = start_viewer(a.cmd)
    log = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=["--enable-webgl", "--enable-unsafe-swiftshader"])
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(a.out),
                                      record_video_size={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.set_default_timeout(180_000)
            page.goto(url)
            page.locator("canvas").first.wait_for(state="visible", timeout=60_000)
            page.wait_for_timeout(4000)
            # WHY hide toasts: headless Chrome renders WebGL in software and viser says so; never seen on a GPU
            page.add_style_tag(content="[class*='Notification'], [class*='notification'] { display: none !important; }")

            def shot(name):
                page.screenshot(path=str(a.out / f"{name}.png"))

            def status():
                body = page.locator("body").inner_text()
                m = re.search(r"Now:.*?margin [0-9.]+", body, re.DOTALL)
                return " ".join(m.group(0).split()) if m else "?"

            def slider(label, value, wait=1500):
                target = page.get_by_text(label, exact=True).evaluate(
                    "e => (e.matches('label') ? e : e.querySelector('label'))?.htmlFor")
                box = page.locator(f'[id="{target}"]').locator("xpath=..").locator('input:not([type="hidden"])')
                box.fill(str(value))
                box.press("Enter")
                page.wait_for_timeout(wait)

            def choose(label, option, wait=2000):
                page.get_by_label(label, exact=True).click()
                page.get_by_role("option", name=option, exact=True).click()
                page.wait_for_timeout(wait)

            def button(name, wait=1200):
                page.get_by_role("button", name=name, exact=True).first.click()
                page.wait_for_timeout(wait)

            def check(label, on, wait=1500):
                box = page.get_by_label(label, exact=True)
                if box.is_checked() != on:
                    box.click()
                page.wait_for_timeout(wait)

            page.wait_for_timeout(1500)
            shot("01-optimised")
            log.append(f"opened (optimised, reachable, highest): {status()}")
            slider("Width (mm)", a.wide, 2500)
            shot("02-wide-gaps")
            log.append(f"box {a.wide} mm wide: {status()}")
            for _ in range(2):
                button("next ▶", 1300)
            shot("03-slice-step")
            choose("Slice across", "width (x)", 2000)
            for _ in range(4):
                button("next ▶", 900)
            shot("04-slice-x")
            check("All slices (every gap, 3-D)", True, 2000)
            shot("05-all-slices")
            check("All slices (every gap, 3-D)", False, 800)
            choose("Slice across", "height (z)", 1500)
            choose("Workspace kind", "top_down", 2000)
            button("Optimise", 12000)
            shot("06-optimised-top-down")
            log.append(f"optimised, top down: {status()}")
            button("2", 2500)
            shot("07-option-2")
            log.append(f"option 2: {status()}")
            canvas = max(page.locator("canvas").all(), key=lambda c: (c.bounding_box() or {"width": 0})["width"])
            b = canvas.bounding_box()
            cx, cy = b["x"] + b["width"] * 0.5, b["y"] + b["height"] * 0.5
            page.mouse.move(cx + 150, cy)
            page.mouse.down()
            page.mouse.move(cx - 90, cy - 30, steps=40)
            page.mouse.up()
            page.wait_for_timeout(1500)
            shot("08-orbit")
            video = page.video.path()
            ctx.close()
            browser.close()
            log.append(f"video: {video}")
    finally:
        import os
        import signal

        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    (a.out / "record.log").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


if __name__ == "__main__":
    sys.exit(main())
