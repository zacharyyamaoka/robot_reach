"""Screenshots of the compare viewer, from the real viewer in headless Chrome (the PR's and the docs' pictures).

    taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach --extra viz --with playwright==1.55.0 \
        python docs/media/compare/shoot.py OUT_DIR RESULT_DIR [RESULT_DIR ...]

Drives the page like a person: the Workspace dropdown (lock step), a mouse DRAG on a base gizmo's x arrow (the arrow's
pixel is projected from the client's own camera), the section outlines, and the work box. Asserts what each step must
change on the server (the level of every robot, the dragged base's pose) and fails loudly otherwise.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from robot_reach import compare
from robot_reach.compare_viewer import CompareViewer


def project(client, world: np.ndarray, box: dict) -> tuple[float, float]:
    """World point -> page pixel through the client's camera (pinhole, vertical fov)."""
    cam = client.camera
    pos, look, up = (np.asarray(v, float) for v in (cam.position, cam.look_at, cam.up_direction))
    f = look - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    d = np.asarray(world, float) - pos
    z = d @ f
    t = np.tan(cam.fov / 2)
    x_ndc = (d @ r) / (z * t * box["width"] / box["height"])
    y_ndc = (d @ u) / (z * t)
    return box["x"] + (x_ndc + 1) / 2 * box["width"], box["y"] + (1 - y_ndc) / 2 * box["height"]


def main(out: str, folders: list[str]) -> int:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmp = compare(folders)
    viewer = CompareViewer(cmp, port=0)
    shots = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=["--enable-webgl", "--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(viewer.url)
            page.get_by_text("Reach compare").first.wait_for(timeout=30_000)
            time.sleep(4)
            # the headless browser's "Software WebGL rendering detected" notice covers the scene: close it
            page.evaluate("document.querySelectorAll('[class*=Notification] button').forEach(b => b.click())")

            def shot(name: str):
                time.sleep(1.5)
                path = out_dir / f"{len(shots) + 1:02d}-{name}.png"
                page.screenshot(path=str(path))
                shots.append(path)

            def pick_level(label: str):
                page.get_by_label("Workspace", exact=True).click()
                page.get_by_role("option", name=label, exact=True).click()

            shot("reachable")
            pick_level("hemisphere")
            time.sleep(1.0)
            assert cmp.level == "hemisphere", cmp.level  # one dropdown, every robot
            shot("hemisphere-lock-step")

            # drag the biggest robot's base along +x with the mouse (the other gizmos hidden so its arrow is on top)
            big = max(cmp.names, key=lambda n: cmp.volumes("reachable")[n])
            for n, c in viewer.controls.items():
                c.visible = n == big
            time.sleep(1.5)  # WHY: the hidden gizmos must reach the page before the press, or theirs takes the drag
            client = next(iter(viewer.server.get_clients().values()))
            canvas = page.locator("canvas").first.bounding_box()
            scale = float(viewer.controls[big].scale)
            before = cmp.poses[big].copy()
            x0, y0 = project(client, np.array([0.8 * scale, 0.0, 0.0]), canvas)
            x1, y1 = project(client, np.array([0.8 * scale + 1.4, 0.0, 0.0]), canvas)
            print(f"drag {big} gizmo x arrow: ({x0:.0f}, {y0:.0f}) -> ({x1:.0f}, {y1:.0f}) px, canvas {canvas}", flush=True)
            if "--debug" in sys.argv:
                page.screenshot(path=str(out_dir / "debug-before-drag.png"))
            page.mouse.move(x0, y0)
            page.mouse.down()
            for k in range(1, 21):
                page.mouse.move(x0 + (x1 - x0) * k / 20, y0 + (y1 - y0) * k / 20)
                time.sleep(0.03)
            page.mouse.up()
            time.sleep(1.0)
            for c in viewer.controls.values():
                c.visible = True
            moved = cmp.poses[big] - before
            print(f"dragged {big}: base moved by {np.round(moved[:3], 3)} m", flush=True)
            assert moved[0] > 0.3, f"the drag did not move {big}'s base: {moved}"
            shot(f"gizmo-dragged-{big}")

            page.get_by_label("Outlines on the plane", exact=True).check()
            pick_level("dexterous")
            time.sleep(1.0)
            shot("dexterous-section-outlines")

            page.get_by_role("button", name="Every base back to the origin", exact=True).click()
            page.get_by_label("Outlines on the plane", exact=True).uncheck()
            page.get_by_role("button", name="Frame the box", exact=True).click()
            pick_level("top_down")
            time.sleep(1.0)
            assert not cmp.poses[big].any() and viewer.coverage is not None
            shot("box-coverage-top-down")
            page.set_viewport_size({"width": 900, "height": 1000})
            shot("narrow-900")
            browser.close()
            assert not errors, errors
    finally:
        viewer.close()
    print("\n".join(str(s) for s in shots))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("--")]))
