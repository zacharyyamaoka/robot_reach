#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright==1.55.0", "Pillow==11.3.0"]
# ///
"""Look at the built docs in headless Chrome: every page at desktop and phone width, every embedded viewer scene loaded
and dragged. Never opens a visible window.

    uv run --script docs/shoot_site.py out/docs_site OUT_DIR [--url https://zacharyyamaoka.github.io/robot_reach/docs/]

Serves the folder on a loopback port inside this process (or reads `--url`), then per page and width: console errors,
failed requests, horizontal overflow (scrollWidth > innerWidth), a screenshot; per scene: the WebGL canvas' pixel
spread before and after a mouse drag (0 = blank; a change = it orbits). Writes OUT_DIR/results.json and the PNGs;
exits 1 when a page or scene fails.

WHY SwiftShader flags: the headless-viser skill's launch args; viser shows a 'Software WebGL rendering' toast there,
which is hidden before a shot (it never shows on a GPU).
"""

from __future__ import annotations

import functools
import http.server
import json
import sys
import threading
import time
from pathlib import Path

from PIL import Image, ImageChops, ImageStat
from playwright.sync_api import sync_playwright

WIDTHS = {"desktop": (1280, 860), "phone": (390, 844)}
# WHY GitHub's API: Material's repo widget (stars, forks, latest release) calls api.github.com from the reader's
# browser: releases/latest is a 404 (no release yet) and many page loads in a row hit its unauthenticated rate limit
# (403). Neither is the site. The console line they cause is generic, so 4xx are judged by the failed-requests list
# (which names the URL), not the console.
KNOWN_FAILED = ("api.github.com/repos/zacharyyamaoka/robot_reach",)
KNOWN = ("Failed to load resource: the server responded with a status of 40", "Software WebGL", "favicon",
         "GroupMarkerNotSet", "WebGL2RenderingContext", "Automatic fallback to software WebGL")


def serve(directory: Path):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

    handler = functools.partial(Quiet, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/"


def pages_of(site: Path) -> list[str]:
    out = []
    for index in sorted(site.rglob("index.html")):
        rel = index.parent.relative_to(site).as_posix()
        if rel.startswith(("search", "scenes", "assets")):
            continue
        out.append("" if rel == "." else rel + "/")
    return out


def spread(png: Path) -> float:
    return float(ImageStat.Stat(Image.open(png).convert("L")).stddev[0])


def differs(a: Path, b: Path) -> float:
    diff = ImageChops.difference(Image.open(a).convert("L"), Image.open(b).convert("L"))
    return float(ImageStat.Stat(diff).mean[0])


def main() -> int:
    site, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    base = sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else None
    httpd = None
    if base is None:
        httpd, base = serve(site)
    results, failed_any = [], False
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True,
                                     args=["--enable-webgl", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        try:
            for rel in pages_of(site):
                for label, (w, h) in WIDTHS.items():
                    ctx = browser.new_context(viewport={"width": w, "height": h})
                    page = ctx.new_page()
                    errors, failed = [], []
                    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
                    page.on("pageerror", lambda e: errors.append("pageerror: " + str(e)))
                    page.on("requestfailed", lambda r: failed.append(r.url[:140]))
                    page.on("response", lambda r: failed.append(f"{r.status} {r.url[:140]}") if r.status >= 400 else None)
                    page.goto(base + rel, wait_until="load")
                    time.sleep(0.6)
                    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                    slug = (rel.strip("/").replace("/", "__") or "home") + f"-{label}"
                    page.screenshot(path=str(out / f"{slug}.png"))
                    scenes = []
                    frames = page.locator("iframe.reach-scene")
                    for i in range(frames.count()):
                        frame = frames.nth(i)
                        frame.scroll_into_view_if_needed()
                        box = frame.bounding_box()
                        time.sleep(7.0)  # the client boots, reads the scene, plays its first seconds
                        fr = frame.content_frame
                        try:  # close viser's headless-only "Software WebGL" toast so it does not cover the shot
                            fr.locator("[class*='Notification'] button").first.click(timeout=1500)
                            time.sleep(0.3)
                        except Exception:
                            pass
                        has_canvas = fr.locator("canvas").count() > 0
                        a, b = out / f"{slug}-scene{i}-a.png", out / f"{slug}-scene{i}-b.png"
                        frame.screenshot(path=str(a))
                        cx, cy = box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.45
                        page.mouse.move(cx, cy)
                        page.mouse.down()
                        page.mouse.move(cx + box["width"] * 0.25, cy + 20, steps=12)
                        page.mouse.up()
                        time.sleep(0.8)
                        frame.screenshot(path=str(b))
                        scene = {"src": frame.get_attribute("src")[:90], "canvas": has_canvas, "spread": round(spread(a), 1),
                                 "orbit_change": round(differs(a, b), 2),
                                 "width": round(box["width"]), "right_edge": round(box["x"] + box["width"])}
                        scene["ok"] = has_canvas and scene["spread"] > 8 and scene["orbit_change"] > 0.5 and scene["right_edge"] <= w
                        scenes.append(scene)
                    bad_errors = [e for e in errors if not any(k in e for k in KNOWN)]
                    failed = [f for f in failed if not any(k in f for k in KNOWN_FAILED)]
                    row = {"page": rel or "/", "width": label, "overflow_px": overflow, "errors": bad_errors,
                           "failed": failed, "scenes": scenes, "png": f"{slug}.png"}
                    row["ok"] = overflow <= 0 and not bad_errors and not failed and all(s["ok"] for s in scenes)
                    failed_any |= not row["ok"]
                    results.append(row)
                    print(json.dumps(row), flush=True)
                    ctx.close()
        finally:
            browser.close()
            if httpd is not None:
                httpd.shutdown()
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"{sum(r['ok'] for r in results)}/{len(results)} page views ok, "
          f"{sum(len(r['scenes']) for r in results)} scene views")
    return 1 if failed_any else 0


if __name__ == "__main__":
    sys.exit(main())
