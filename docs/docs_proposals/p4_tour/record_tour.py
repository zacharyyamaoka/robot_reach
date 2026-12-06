#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.55.0"]
# ///
"""Proposal 4's media: drive the REAL live viewer (GUI and all) in headless Chrome and record it.

    uv run --script record_tour.py OUT_DIR

Launches `python -m robot_reach view out/ur5e --port 0` (owned here: own process group, stopped by PID), clicks a
voxel on the canvas (real mouse), presses Next ▶ through its answers, flips an IK-configuration toggle, and writes
stills + tour.webm into OUT_DIR. A step whose control is missing is logged in steps.json, never faked.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
CMD = ["taskset", "-c", "2-5,16,17", "uv", "run", "--frozen", "--project", str(ROOT), "--extra", "viz", "python", "-m",
       "robot_reach", "view", str(ROOT / "out" / "ur5e"), "--port", "0"]


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(CMD, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)
    steps, log = [], []
    try:
        url, t0 = None, time.time()
        while url is None and time.time() - t0 < 180:
            line = proc.stdout.readline()
            if not line:
                break
            log.append(line.rstrip())
            m = re.search(r"READY (http://\S+)", line)
            url = m.group(1) if m else None
        if url is None:
            raise SystemExit("viewer never printed READY:\n" + "\n".join(log[-20:]))
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True,
                                         args=["--enable-webgl", "--enable-unsafe-swiftshader"])
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(out / "raw"),
                                      record_video_size={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.goto(url)
            page.locator("canvas").first.wait_for(state="visible", timeout=60_000)
            page.wait_for_timeout(5000)
            page.add_style_tag(content="[class*='Notification'],[class*='notification']{display:none!important}")
            canvas = max(page.locator("canvas").all(), key=lambda c: (c.bounding_box() or {"width": 0})["width"])
            box = canvas.bounding_box()
            cx, cy = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.55

            def text():
                return page.locator("body").inner_text(timeout=120_000)

            def shot(name):
                page.screenshot(path=str(out / f"{name}.png"))
                steps.append({"shot": name, "t": round(time.time() - t0, 1)})

            shot("01-open")
            clicked = False
            for dx, dy in ((0, 0), (-40, 20), (30, -30), (-60, -10), (50, 40)):
                before = text()
                page.mouse.click(cx + dx, cy + dy)
                page.wait_for_timeout(1800)
                if text() != before:
                    clicked = True
                    break
            steps.append({"step": "click voxel", "changed": clicked})
            shot("02-clicked")
            for k in range(3):
                btn = page.get_by_role("button", name=re.compile(r"Next"))
                if not btn.count():
                    steps.append({"skipped": "Next button"})
                    break
                btn.first.click()
                page.wait_for_timeout(1300)
                m = re.search(r"(\d+) / (\d+)", text())
                steps.append({"step": f"next {k + 1}", "counter": m.group(0) if m else None})
            shot("03-next")
            toggle = page.get_by_role("button", name=re.compile(r"elbow down|down", re.I))
            if toggle.count():
                toggle.first.click()
                page.wait_for_timeout(2000)
                steps.append({"step": "toggle elbow down off"})
                shot("04-config")
            else:
                steps.append({"skipped": "elbow toggle"})
            page.wait_for_timeout(800)
            ctx.close()
            browser.close()
        vids = sorted((out / "raw").glob("*.webm"))
        if vids:
            shutil.move(str(vids[-1]), out / "tour.webm")
        shutil.rmtree(out / "raw", ignore_errors=True)
    finally:
        os.killpg(proc.pid, signal.SIGTERM)  # WHY the group: uv -> python; stopped by the PID this script started
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        (out / "steps.json").write_text(json.dumps({"steps": steps, "server_log": log[-10:]}, indent=1))
    print(json.dumps(steps))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
