#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.55.0", "Pillow==11.3.0"]
# ///
"""Headless Chrome evidence for static doc pages and viser embeds (the headless-viser skill's launch args).

    uv run --script shoot.py SPEC.json

SPEC: [{"url": ..., "png": ..., "size": [w, h], "wait": s, "full": bool, "video": path|null, "orbit": bool,
        "click": css|null}]. Prints one JSON line per shot: console errors, page errors, failed requests, and the
WebGL canvas's pixel spread (0 = blank). Never opens a visible window.
"""

from __future__ import annotations

import functools
import http.server
import json
import shutil
import threading
import sys
import time
from pathlib import Path

from PIL import Image, ImageStat
from playwright.sync_api import sync_playwright


def canvas_spread(png: Path) -> float:
    im = Image.open(png).convert("L")
    return float(ImageStat.Stat(im).stddev[0])


def hide_toasts(page) -> None:
    for frame in page.frames:
        try:
            frame.add_style_tag(content="[class*='Notification'],[class*='notification']{display:none!important}")
        except Exception:
            pass


def serve(directory: str) -> tuple[http.server.ThreadingHTTPServer, str]:
    """A loopback static server inside this process (port 0), so it dies with it: no orphan to stop."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=directory)
    handler.log_message = lambda *a, **k: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def main(spec_path: str) -> None:
    spec = json.loads(Path(spec_path).read_text())
    servers = {}
    for shot in spec:  # "serve": a folder -> "{base}" in its url is that folder's http root
        if shot.get("serve") and shot["serve"] not in servers:
            servers[shot["serve"]] = serve(shot["serve"])
        if shot.get("serve"):
            shot["url"] = shot["url"].replace("{base}", servers[shot["serve"]][1])
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True,
                                     args=["--enable-webgl", "--enable-unsafe-swiftshader",
                                           "--allow-file-access-from-files"])
        try:
            for shot in spec:
                w, h = shot.get("size", [1280, 800])
                ctx_kw = {"viewport": {"width": w, "height": h}, "device_scale_factor": shot.get("scale", 1)}
                vid_dir = None
                if shot.get("video"):
                    vid_dir = Path(shot["video"]).with_suffix(".tmpdir")
                    vid_dir.mkdir(parents=True, exist_ok=True)
                    ctx_kw["record_video_dir"] = str(vid_dir)
                    ctx_kw["record_video_size"] = {"width": w, "height": h}
                ctx = browser.new_context(**ctx_kw)
                page = ctx.new_page()
                errors, failed = [], []
                page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
                page.on("pageerror", lambda e: errors.append("pageerror: " + str(e)))
                page.on("requestfailed", lambda r: failed.append(r.url[:120]))
                page.goto(shot["url"], wait_until="load")
                hide_toasts(page)
                if shot.get("element"):
                    page.locator(shot["element"]).first.scroll_into_view_if_needed()
                time.sleep(shot.get("wait", 4))
                # WHY hide viser's toasts: headless Chrome renders WebGL in software and viser says so in a toast;
                # on a GPU it never appears (site/record_media.py does the same).
                hide_toasts(page)
                if shot.get("orbit"):
                    page.mouse.move(w * 0.5, h * 0.5)
                    page.mouse.down()
                    page.mouse.move(w * 0.5 + 220, h * 0.5 - 40, steps=20)
                    page.mouse.up()
                    time.sleep(1.0)
                if shot.get("click"):
                    page.click(shot["click"])
                    time.sleep(shot.get("after_click", 3))
                png = Path(shot["png"])
                png.parent.mkdir(parents=True, exist_ok=True)
                if shot.get("element_png"):
                    page.locator(shot["element"]).first.screenshot(path=shot["element_png"])
                if shot.get("full"):
                    # WHY a tall viewport, not full_page: full_page stitches and paints sticky headers mid-page
                    tall = min(int(page.evaluate("document.documentElement.scrollHeight")), 9000)
                    page.set_viewport_size({"width": w, "height": tall})
                    time.sleep(2.0)
                page.screenshot(path=str(png))
                ctx.close()
                if vid_dir is not None:
                    vids = sorted(vid_dir.glob("*.webm"))
                    if vids:
                        shutil.move(str(vids[-1]), shot["video"])
                    shutil.rmtree(vid_dir, ignore_errors=True)
                print(json.dumps({"png": str(png), "spread": round(canvas_spread(png), 1), "errors": errors[:8],
                                  "failed": failed[:8]}), flush=True)
        finally:
            browser.close()
            for httpd, _ in servers.values():
                httpd.shutdown()


if __name__ == "__main__":
    main(sys.argv[1])
