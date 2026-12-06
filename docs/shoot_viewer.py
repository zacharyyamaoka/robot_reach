"""Drive the reach viewer in headless Chrome and screenshot every panel and interaction (lane C, 2026-12-06 feedback).

    uv run --extra viz --with playwright==1.55.0 --with Pillow python docs/shoot_viewer.py /tmp/viewer-shots

The viewer runs in THIS process (so the 3-D points a real mouse must hit are projected with the browser's own camera);
every interaction below is a real click, drag or keystroke in the page, never a Python call standing in for it. Writes
full-page PNGs plus small copies under docs/media/viewer/ and `report.json` (what each step checked).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import robot_reach as rr
from robot_reach.codes import Code
from robot_reach.robots import five_bar, ur5e
from robot_reach.viewer import ReachViewer

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/viewer-shots")
MEDIA = Path(__file__).resolve().parent / "media" / "viewer"
W, H = 1440, 1000


def results():
    """The closed-form UR5e on a floor (z = 0, so some IK solutions collide) and the five-bar example. `--cache DIR`
    saves them once and reloads them (rr.load rebuilds the built-in arms)."""
    cache = Path(sys.argv[sys.argv.index("--cache") + 1]) if "--cache" in sys.argv else None
    out = {}
    for name, make in (("ur5e", lambda: rr.analyze(ur5e(), rr.ReachConfig(step=0.09, floor_z=0.0))),
                       ("five_bar", lambda: rr.analyze(five_bar(), rr.ReachConfig()))):
        if cache is not None and (cache / name / "result.json").exists():
            out[name] = rr.load(cache / name)
            continue
        out[name] = make()
        if cache is not None:
            out[name].save(cache / name)
    return out


class Driver:
    def __init__(self, viewer: ReachViewer, page):
        self.v, self.page = viewer, page
        self.log: list[dict] = []
        OUT.mkdir(parents=True, exist_ok=True)
        MEDIA.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- evidence
    def shot(self, name: str, note: str, small: bool = True, clip=None):
        self.settle()
        path = OUT / f"{name}.png"
        self.page.screenshot(path=str(path), clip=clip)
        if small:
            from PIL import Image

            im = Image.open(path).convert("RGB")
            im.thumbnail((960, 960))  # small: JPEG ~80 kB each, the full PNGs stay in OUT
            im.save(MEDIA / f"{name}.jpg", quality=78, optimize=True)
        self.log.append({"shot": name, "note": note})
        getattr(self, "steps", []).append(name)
        print(f"shot {name}: {note}", flush=True)

    def check(self, ok: bool, what: str):
        self.log.append({"check": what, "ok": bool(ok)})
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            raise AssertionError(what)

    def wait_until(self, cond, timeout: float = 120.0):
        t0 = time.time()
        while not cond() and time.time() - t0 < timeout:
            self.page.wait_for_timeout(250)
        self.settle(0.8)

    def settle(self, s: float = 0.6):
        self.page.wait_for_timeout(int(s * 1000))

    # ---------------------------------------------------------------- GUI by visible label
    def button(self, text: str):
        self.page.get_by_role("button", name=text, exact=True).first.click()
        self.settle(0.5)

    def folder(self, title: str):
        """Scroll a panel folder's title into view (the panel scrolls; the 3-D view stays)."""
        el = self.page.get_by_text(title, exact=True).first
        el.scroll_into_view_if_needed()
        self.page.evaluate("(t) => { const el = [...document.querySelectorAll('*')].find(e => e.childElementCount === 0 && e.textContent.trim() === t);"
                           " el && el.scrollIntoView({block: 'start'}); }", title)
        self.settle(0.4)

    def open_folder(self, title: str, probe: str):
        """Unfold a folder (click its title) when `probe`, a control inside it, is not visible."""
        self.folder(title)
        if not self.page.get_by_text(probe, exact=True).first.is_visible():
            self.page.get_by_text(title, exact=True).first.click()
            self.settle(0.6)
        self.folder(title)

    def select(self, label: str, option: str):
        box = self.page.get_by_label(label, exact=True).first
        box.click()
        self.page.get_by_role("option", name=option, exact=True).first.click()
        self.settle(0.6)

    def checkbox(self, label: str, value: bool):
        box = self.page.get_by_label(label, exact=True).first
        if box.is_checked() != value:
            box.click()
        self.settle(0.6)

    # ---------------------------------------------------------------- 3-D: project with the browser's camera
    def frame(self, target, distance: float, direction=(1.0, -1.2, 0.8)):
        """Point the browser's camera at `target` from `distance` (framing only; nothing is clicked)."""
        dvec = np.asarray(direction, float)
        dvec /= np.linalg.norm(dvec)
        for client in self.v.server.get_clients().values():
            client.camera.look_at = tuple(float(x) for x in target)
            client.camera.position = tuple(float(x) for x in np.asarray(target, float) + dvec * distance)
        self.settle(1.0)

    def canvas_box(self):
        canvases = self.page.locator("canvas").all()
        return max((c.bounding_box() for c in canvases), key=lambda b: (b or {"width": 0})["width"])

    def project(self, xyz) -> tuple[float, float]:
        cam = next(iter(self.v.server.get_clients().values())).camera
        pos, look, up = (np.asarray(x, float) for x in (cam.position, cam.look_at, cam.up_direction))
        f = look - pos
        f /= np.linalg.norm(f)
        r = np.cross(f, up)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        d = np.asarray(xyz, float) - pos
        x, y, z = d @ r, d @ u, d @ f
        box = self.canvas_box()
        t = np.tan(cam.fov / 2)
        ndc_x, ndc_y = x / (z * t * (box["width"] / box["height"])), y / (z * t)
        return box["x"] + (ndc_x + 1) / 2 * box["width"], box["y"] + (1 - ndc_y) / 2 * box["height"]


def main():
    from playwright.sync_api import sync_playwright

    res = results()
    v = ReachViewer(res, port=0)
    v.run(block=False)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True, args=["--enable-webgl", "--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": W, "height": H})
            errors = []
            steps = []  # the last shot taken, to place an error in the run
            page.on("pageerror", lambda e: errors.append(f"{e} (after {steps[-1:]})"))
            page.on("console", lambda m: errors.append(f"{m.text} {m.location.get('url', '')} (after {steps[-1:]})")
                    if m.type == "error" else None)
            page.goto(v.url)
            page.wait_for_selector("canvas", timeout=30_000)
            try:
                page.get_by_text("Points", exact=True).first.wait_for(timeout=30_000)
            except Exception:
                OUT.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(OUT / "00-load-failed.png"))
                print("load failed; errors:", errors[:5], flush=True)
                raise
            d = Driver(v, page)
            d.steps = steps
            d.settle(3.0)
            run(d)
            # WHY one known error allowed: main's viewer (before this change) logs the same revoked-blob 404 once while the
            # page loads, before anything is clicked (measured 2026-12-06); any other error, or this one later, fails.
            known = [e for e in errors if "ERR_FILE_NOT_FOUND blob:" in e and e.endswith("(after [])")]
            d.check(len(known) <= 1 and not [e for e in errors if e not in known], f"no page errors / console errors ({errors[:3]})")
            browser.close()
        (OUT / "report.json").write_text(json.dumps(d.log, indent=1))
    finally:
        v.stop()


def front_voxels(d: Driver, reach, idx: np.ndarray) -> list[int]:
    """Shown voxels a click would hit, nearest the camera first: projected on screen, none closer within 9 px."""
    cam = next(iter(d.v.server.get_clients().values())).camera
    pos = np.asarray(cam.position, float)
    px = np.array([d.project(reach.positions[p]) for p in idx])
    depth = np.linalg.norm(reach.positions[idx] - pos, axis=1)
    box = d.canvas_box()
    out = []
    for k in np.argsort(depth):
        near = np.linalg.norm(px - px[k], axis=1) < 9
        inside = box["x"] + 40 < px[k, 0] < box["x"] + box["width"] - 40 and box["y"] + 40 < px[k, 1] < box["y"] + box["height"] - 40
        if inside and depth[k] <= depth[near].min() + 1e-9:
            out.append(int(idx[k]))
    return out


def click_voxel(d: Driver, want) -> int:
    """Real mouse click on the front-most shown voxel for which `want(p)` holds; returns the point selected."""
    reach = d.v._current_layer()
    for p in front_voxels(d, reach, np.asarray(d.v.visible_index)):
        if not want(p):
            continue
        x, y = d.project(reach.positions[p])
        d.page.mouse.click(x, y)
        d.settle(1.0)
        if d.v.sel_point is not None:
            return d.v.sel_point
    raise AssertionError("no voxel to click")


def mixed_first(reach):
    """A point whose first-shown orientation has working AND rejected IK answers."""
    from robot_reach.viewer_state import PointAnswers

    def want(p):
        pa = PointAnswers(reach, p)
        o, _ = pa.first()
        at = pa.answers_at(o)
        return any(a.ok for a in at) and any(not a.ok and a.code != Code.NO_SOLUTION for a in at)

    return want


def _hue_mask(img: np.ndarray, name: str) -> np.ndarray:
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return {"green": (g > r + 50) & (g > b + 25), "blue": (b > r + 80) & (b > g + 30), "red": (r > g + 90) & (r > b + 40)}[name]


def drag_gizmo(d: Driver, center, pixels: float = 45.0) -> bool:
    """Real mouse drag on a transform-control arrow, found by its colour in a screenshot near the gizmo: press on the
    arrow's cone (the arrow pixel farthest from the gizmo's centre, a little inward), move along the arrow. True when
    the gizmo moved."""
    from io import BytesIO

    from PIL import Image

    cx, cy = d.project(center)
    for name in ("green", "blue", "red"):
        img = np.asarray(Image.open(BytesIO(d.page.screenshot())).convert("RGB")).astype(int)
        yy, xx = np.nonzero(_hue_mask(img, name))
        dist = np.hypot(xx - cx, yy - cy)
        keep = dist < 260
        if keep.sum() < 30:
            continue
        xx, yy, dist = xx[keep], yy[keep], dist[keep]
        k = int(np.argmax(dist))
        tip = np.array([xx[k], yy[k]], float)
        u = (tip - (cx, cy)) / max(np.linalg.norm(tip - (cx, cy)), 1e-9)
        start = tip - u * 6
        before = (np.array(d.v.tool_gizmo.position), np.array(d.v.tool_gizmo.wxyz))
        d.page.mouse.move(*start)
        if "--debug" in sys.argv:
            from PIL import ImageDraw

            dbg = Image.fromarray(img.astype(np.uint8))
            ImageDraw.Draw(dbg).ellipse([start[0] - 5, start[1] - 5, start[0] + 5, start[1] + 5], outline=(0, 0, 0), width=2)
            ImageDraw.Draw(dbg).ellipse([cx - 5, cy - 5, cx + 5, cy + 5], outline=(255, 0, 255), width=2)
            dbg.crop((int(cx) - 300, int(cy) - 300, int(cx) + 300, int(cy) + 300)).save(OUT / f"debug-press-{name}.png")
        d.page.mouse.down()
        for k in range(1, 13):
            d.page.mouse.move(*(start + u * pixels * k / 12))
            d.page.wait_for_timeout(40)
        d.page.mouse.up()
        d.settle(1.5)
        moved = np.linalg.norm(np.array(d.v.tool_gizmo.position) - before[0])
        print(f"drag on the {name} arrow at {start.round()} -> gizmo moved {moved * 1000:.0f} mm", flush=True)
        if moved > 1e-3:
            return True
    return False


def click_map(d: Driver, a_deg: float, b_deg: float):
    """Real mouse click on the joint-map picture at (a, b) degrees."""
    d.folder("Joint space")
    imgs = [im for im in d.page.locator("img").all() if (im.bounding_box() or {"width": 0})["width"] > 150]
    img = imgs[0]
    img.scroll_into_view_if_needed()
    d.settle(0.3)
    bb = img.bounding_box()
    fr = d.v._frames[d.v.g_fig.value]
    tx, ty = fr.to_pixel(a_deg, b_deg)
    d.page.mouse.click(bb["x"] + tx / fr.width * bb["width"], bb["y"] + ty / fr.height * bb["height"])
    d.settle(1.5)


def run(d: Driver):
    from robot_reach.failures import reason_text
    from robot_reach.viewer import wxyz_matrix

    v, page = d.v, d.page
    try:
        page.locator(".mantine-Notification-root button").first.click(timeout=2000)
    except Exception:
        pass
    d.shot("01-start", "UR5e on open: Points panel first, the reach map coloured by workspace level")
    if "--explore" in sys.argv:
        print(page.evaluate("() => [...document.querySelectorAll('label')].map(l => l.textContent.trim()).slice(0, 200)"))
        return
    # ---- 1. Points: the fields ARE the ReachConfig
    d.folder("Points")
    tilt = page.get_by_label("Tilt step (°)", exact=True).first
    tilt.fill("60")
    tilt.press("Tab")
    d.settle(1.0)
    d.check(abs(v.g_tilt.value - 60) < 1e-9 and not v.g_pts_compute.disabled and "tilt_step_deg=60" in v.g_pts_code.content,
            "typing Tilt step 60 lights Compute and the Python shows tilt_step_deg=60")
    d.shot("02-points-edited", "Points panel: Tilt step edited, the old map hides, the ReachConfig Python follows")
    d.button("Reset")
    d.check(v.g_pts_compute.disabled and len(v.visible_index) > 0, "Reset restores the computed map")
    d.checkbox("Show box", True)
    step = page.get_by_label("Box set step (mm)", exact=True).first
    step.fill("120")
    step.press("Tab")
    name = page.locator("xpath=//label[normalize-space()='Set name']/ancestor::div[contains(@class,'mantine-Flex-root')][1]//input")
    name.fill("belt")
    name.press("Tab")
    d.settle(0.5)
    d.button("Add box set")
    d.wait_until(lambda: "computing" not in v.g_tool_md.content)
    d.check("belt" in v.result.points, f"Add box set adds a named PositionSet via with_points ({list(v.result.points)}, "
            f"name field {v.g_set_name.value!r}, {v.g_tool_md.content[:120]!r})")
    d.folder("Point sets")
    d.shot("03-points-box-set", "Box gizmo + Add box set: the belt set drawn at its own voxel, listed with a checkbox")
    d.checkbox("Show box", False)
    # ---- 2. Workspace panel
    d.folder("Workspace")
    d.shot("04-workspace-panel", "Workspace: only how the answer is shown (colour by, legend rows, cube size, cut, blob, FK cloud)")
    # ---- 3. Selected point: a real click on a voxel with working AND rejected answers
    p = click_voxel(d, mixed_first(v.reach))
    d.check(v.sel_point == p and v.sel_answer is not None and v.sel_answer.ok, f"clicking voxel {p} selects it, a working answer first")
    d.frame((v.reach.positions[p] + (0.0, 0.0, 0.3)) / 2, 0.75 * v.extent)  # the arm from its base to the point
    d.folder("Selected point")
    d.shot("05-selected-point", f"Selected point: two steppers, {v.stepper_labels()[0]} and {v.stepper_labels()[1]}")
    o0, key = v.sel_o, v.sel_key
    d.button("orientation ▶")
    d.button("orientation ▶")
    d.check(v.sel_key == key and v.sel_answer.ok and v.sel_answer.config == key[1] and v.sel_o != o0,
            f"orientation ▶ x2 keeps the IK configuration {key}: {v.stepper_labels()[0]}")
    d.shot("06-step-orientation", f"Step orientation twice: {v.stepper_labels()[0]}, same IK configuration")
    for _ in range(len(v.sel_at)):
        if not v.sel_answer.ok:
            break
        d.button("IK solution ▶")
    if v.sel_answer.ok:  # none rejected at this orientation: back to the first one
        first = v.answers.first()[0]
        for _ in range(len(v.sel_walk)):
            if v.sel_o == first:
                break
            d.button("◀ orientation")
        for _ in range(len(v.sel_at)):
            if not v.sel_answer.ok:
                break
            d.button("IK solution ▶")
    a = v.sel_answer
    d.check(not a.ok and reason_text(a.code) in v.g_sol_md.content, f"IK solution ▶ reaches a rejected answer: {reason_text(a.code)}")
    d.shot("07-invalid-solution", f"A rejected IK answer: {reason_text(a.code)}, red ghost ({v.stepper_labels()[1]})")
    # ---- 4. Joint map linked both ways
    for _ in range(len(v.sel_at)):
        if v.sel_answer.ok:
            break
        d.button("◀ IK solution")
    d.folder("Joint space")
    d.check(v._marked is not None and v._marked[1] is not None, f"the selected solution is ringed on the joint map at {v._marked}")
    d.shot("08-joint-map-marked", "Joint space: the selected Cartesian solution's (J2, J3) ringed on the slice")
    q_before = v.arm_q.copy()
    click_map(d, -80.0, 60.0)
    d.check(v.sel_point is None and v.arm_q is not None and not np.allclose(v.arm_q, q_before)
            and np.allclose(np.rad2deg(v.arm_q[[1, 2]]), (-80.0, 60.0), atol=3.0) and v.pick_dot.visible,
            f"a click on the joint map poses the arm at J2, J3 = {np.rad2deg(v.arm_q[[1, 2]]).round(1)} and marks its tool point")
    d.shot("09-joint-map-pick", "A click on the joint map: the arm goes there, its tool point marked yellow in 3-D")
    # ---- 5. Jog: tool dragger (a real mouse drag) and the IK stepper at the tool
    d.open_folder("Jog", "Tool dragger")
    d.checkbox("Tool dragger", True)
    d.settle(1.0)
    d.frame(v.tool_gizmo.position, 0.9 * v.extent)
    d.shot("10-tool-dragger", "Jog: the tool dragger on the TCP")
    q_before = v.arm_q.copy()
    c = np.array(v.tool_gizmo.position)
    T0, _ok = v.arm.forward(v.arm_q[None])
    d.check(np.allclose(c, T0[0, :3, 3], atol=1e-6), f"the tool dragger sits on the TCP {np.round(c, 3)}")
    cam = next(iter(v.server.get_clients().values())).camera
    moved = drag_gizmo(d, c)
    T, _ok = v.arm.forward(v.arm_q[None])
    d.check(moved and not np.allclose(v.arm_q, q_before) and np.allclose(T[0, :3, 3], v.tool_gizmo.position, atol=2e-3),
            f"a real mouse drag on the gizmo moved the tool to {np.round(v.tool_gizmo.position, 3)} and IK followed")
    d.shot("11-tool-dragged", "After a real mouse drag: IK followed with the solution nearest the arm's joints")
    for _ in range(3):
        d.button("solution ▶")
    d.check(v._jog_list is not None and f"/{len(v._jog_list)}" in v.g_jog_ik_md.content, f"IK solutions at the tool: {len(v._jog_list or [])}")
    d.shot("12-jog-ik-stepper", "Step IK solution here: every IK solution at the tool pose")
    d.checkbox("Tool dragger", False)
    # ---- 6. Failure view + holes
    d.folder("Workspace")
    d.frame(v.center, 2.1 * v.extent, direction=(1.0, -1.0, 0.9))
    d.select("Colour by", "failure reason")
    d.check(not v.overlay.visible and len(v._legend_rows) > 0 and v._legend_mode == "failures",
            f"failure view: reach map hidden, {len(v._legend_rows)} reason rows")
    d.shot("13-failure-view", "Colour by failure reason: failing voxels by dominant reason, one row per reason")
    label = next(h.label for k, h in v._legend_rows if k == "NO_SOLUTION")
    n_before = len(v.visible_index)
    d.checkbox(label, False)
    d.check(len(v.visible_index) < n_before and "NO_SOLUTION" in v._hidden, "unticking 'no IK solution' hides those voxels")
    d.shot("14-failure-toggled", "'no IK solution' hidden: the policy reasons stand out")
    d.checkbox("Holes only", True)
    d.check("enclosed" in v.g_legend.content, "Holes only: the enclosed failing points")
    d.shot("15-holes", "Holes only (per layer): failing points the workspace encloses, numbered, faint workspace shell")
    d.checkbox("Holes only", False)
    d.select("Colour by", "workspace")
    # ---- 7. Sampling (folded at start)
    d.open_folder("Sampling", "Sample from")
    d.button("Sample a pose")
    d.wait_until(lambda: "sampled 1 of" in v.g_smp_md.content, 60)
    d.check(v.sel_point is not None and v.sel_answer.ok and "sampled 1 of" in v.g_smp_md.content, "Sample a pose selects a checked pose")
    d.shot("16-sampling", "Sampling: a checked pose of the reachable region; the steppers walk from it")
    # ---- 8. five-bar
    page.keyboard.press("Escape")
    d.settle(0.5)
    d.folder("Arm")
    d.select("Arm", "five_bar")
    d.settle(2.0)
    d.check(v.name == "five_bar", "Arm dropdown switches to the five-bar")
    d.shot("17-five-bar", "Five-bar example: Points (position-only: no orientation fields), the plane map")
    click_voxel(d, mixed_first(v.reach))
    for _ in range(8):
        if not v.sel_answer.ok:
            break
        d.button("IK solution ▶")
    d.folder("Selected point")
    d.check(v.arm_ghost and reason_text(v.sel_answer.code) in v.g_sol_md.content,
            f"five-bar rejected answer drawn as a ghost: {reason_text(v.sel_answer.code)}")
    d.shot("18-five-bar-ghost", "Five-bar: a rejected IK answer whose joints the solver returned, drawn red with its reason")
    d.folder("Joint space")
    click_map(d, 100.0, 60.0)
    d.check(np.allclose(np.rad2deg(v.arm_q), (100.0, 60.0), atol=3.0), f"five-bar joint-map click poses J1, J2 = {np.rad2deg(v.arm_q).round(1)}")
    d.shot("19-five-bar-joint-pick", "Five-bar: a click on the joint map poses the arm, its tool point marked")
    d.folder("Workspace")
    d.select("Colour by", "failure reason")
    d.shot("20-five-bar-failures", "Five-bar failure view: joint limits / singular / torque in saturated colours")
    page.set_viewport_size({"width": 900, "height": 1000})
    d.settle(1.5)
    d.shot("21-narrow", "900 px wide: the panel stays readable")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"done in {time.time() - t0:.0f} s")
