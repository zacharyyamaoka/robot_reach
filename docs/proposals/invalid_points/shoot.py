"""Screenshot a REAL running viser prototype in headless Chrome (never a visible window).

    from shoot import serve, browse
    with serve([sys.executable, "p1_overlay_viewer.py", "ur3e", "ur5e"]) as url:
        with browse(url) as page:
            page.choose("Workspace", "hemisphere"); page.shot(out / "p1-hemisphere.png")

`serve` starts the prototype in its own process group, waits for its READY line and stops that group on exit (it
owns only what it started). `browse` collects page errors; `Page.errors` must be empty for a shot to count.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


@contextlib.contextmanager
def serve(cmd: list[str], timeout: float = 240.0):
    # WHY taskset 2-5,16,17: the robot loop may be live on this host (repo CLAUDE.md)
    proc = subprocess.Popen(["taskset", "-c", "2-5,16,17", *cmd], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    try:
        url, lines, end = None, [], time.time() + timeout
        while url is None and time.time() < end:
            line = proc.stdout.readline()
            if not line and proc.poll() is not None:
                break
            lines.append(line)
            m = re.search(r"READY (http://127\.0\.0\.1:\d+/)", line)
            url = m and m.group(1)
        if not url:
            raise RuntimeError("no READY line:\n" + "".join(lines[-30:]))
        yield url
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        with contextlib.suppress(Exception):
            proc.wait(10)


class Page:
    def __init__(self, page):
        self.page = page
        self.errors: list[str] = []
        page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))

    def ready(self, wait_ms: int = 5000):
        self.page.locator("canvas").first.wait_for(state="visible", timeout=60_000)
        self.page.wait_for_timeout(wait_ms)
        # WHY hide toasts: headless Chrome renders WebGL in software and viser says so in a toast (not the app's)
        self.page.add_style_tag(content="[class*='Notification'], [class*='notification'] { display: none !important; }")

    def choose(self, label: str, option: str, wait_ms: int = 3500):
        self.page.get_by_label(label, exact=True).click()
        self.page.get_by_role("option", name=option, exact=True).click()
        self.page.wait_for_timeout(wait_ms)

    def check(self, label: str, on: bool, wait_ms: int = 3000):
        box = self.page.get_by_label(label, exact=True)
        if box.is_checked() != on:
            box.click()
            self.page.wait_for_timeout(wait_ms)

    def orbit(self, dx: float, dy: float, wait_ms: int = 1500):
        canvas = max(self.page.locator("canvas").all(), key=lambda c: (c.bounding_box() or {"width": 0})["width"])
        b = canvas.bounding_box()
        x, y = b["x"] + b["width"] * 0.4, b["y"] + b["height"] * 0.75
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        self.page.mouse.move(x + dx, y + dy, steps=20)
        self.page.mouse.up()
        self.page.wait_for_timeout(wait_ms)

    def zoom(self, delta: float, wait_ms: int = 1200):
        canvas = max(self.page.locator("canvas").all(), key=lambda c: (c.bounding_box() or {"width": 0})["width"])
        b = canvas.bounding_box()
        self.page.mouse.move(b["x"] + b["width"] * 0.4, b["y"] + b["height"] * 0.5)
        for _ in range(4):
            self.page.mouse.wheel(0, delta / 4)
            self.page.wait_for_timeout(100)
        self.page.wait_for_timeout(wait_ms)

    def shot(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(path))


@contextlib.contextmanager
def browse(url: str | None, viewport=(1440, 860), html: str | None = None):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--enable-webgl", "--enable-unsafe-swiftshader"])
        try:
            page = Page(browser.new_page(viewport={"width": viewport[0], "height": viewport[1]}))
            if html is not None:
                page.page.set_content(html)
            else:
                page.page.goto(url)
            yield page
        finally:
            browser.close()
