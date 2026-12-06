"""Screenshots of every viewer prototype, from the real running servers in headless Chrome.

    uv run --project /home/bam/robot_reach --extra viz --with scikit-image --with scipy --with playwright==1.55.0 \
        python docs/proposals/reach_compare/record.py OUT_DIR [p1 p2 p3]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from shoot import browse, serve

PY = sys.executable
NAMES = os.environ.get("RC_NAMES", "ur3e ur5e ur10e").split()


def p1(out: Path, log: dict):
    with serve([PY, "p1_overlay_viewer.py", *NAMES]) as url, browse(url) as page:
        page.ready()
        page.shot(out / "p1-01-reachable-cutaway.png")
        page.choose("Workspace", "hemisphere")
        page.shot(out / "p1-02-hemisphere-cutaway.png")
        page.check("Section outline at y = 0", True)
        page.check("Cutaway (hide y > 0)", False)
        page.shot(out / "p1-03-hemisphere-section.png")
        page.choose("Workspace", "dexterous")
        page.shot(out / "p1-04-dexterous-section.png")
        log["p1"] = page.errors
    # the gizmo's job: the same viewer with the UR10e moved 1.6 m along x (as a drag would leave it)
    with serve([PY, "p1_overlay_viewer.py", *NAMES, "--pose", "ur10e=1.6,0,0"]) as url, browse(url) as page:
        page.ready()
        page.choose("Workspace", "top_down")
        page.zoom(400)
        page.shot(out / "p1-05-moved-topdown.png")
        log["p1_moved"] = page.errors


def p2(out: Path, log: dict):
    with serve([PY, "p2_synced_viewers.py", *NAMES]) as url, browse(url, viewport=(1600, 760)) as page:
        page.page.goto(url)
        page.page.wait_for_timeout(12000)

        def hide_toasts():
            # WHY: headless Chrome renders WebGL in software and viser says so in a toast in every pane (not the app's)
            for frame in page.page.frames[1:]:
                frame.add_style_tag(content="[class*='Notification'], [class*='notification'] { display: none !important; }")

        hide_toasts()
        page.shot(out / "p2-01-reachable.png")
        # change the level in the MIDDLE pane only; the others must follow
        mid = page.page.frame_locator("iframe").nth(1)
        mid.get_by_label("Workspace", exact=True).click()
        mid.get_by_role("option", name="hemisphere", exact=True).click()
        page.page.wait_for_timeout(12000)
        hide_toasts()
        page.shot(out / "p2-02-hemisphere-from-middle-pane.png")
        values = [page.page.frame_locator("iframe").nth(i).get_by_label("Workspace", exact=True).input_value() for i in range(len(NAMES))]
        log["p2_levels_after_middle_change"] = values  # evidence, not an error
        # orbit the LEFT pane; the others must copy its camera
        box = page.page.locator("iframe").nth(0).bounding_box()
        x, y = box["x"] + box["width"] * 0.35, box["y"] + box["height"] * 0.7
        page.page.mouse.move(x, y)
        page.page.mouse.down()
        page.page.mouse.move(x + 160, y - 60, steps=25)
        page.page.mouse.up()
        page.page.wait_for_timeout(6000)
        hide_toasts()
        page.shot(out / "p2-03-orbit-left-pane.png")
        log["p2"] = page.errors


def p3(out: Path, log: dict):
    with serve([PY, "p3_difference.py", "view", *NAMES]) as url, browse(url) as page:
        page.ready()
        page.choose("A", "ur5e")
        page.choose("B", "ur10e")
        page.shot(out / "p3-01-ur5e-vs-ur10e-hemisphere.png")
        page.check("Show 'both'", False)
        page.shot(out / "p3-02-only-the-difference.png")
        page.choose("B", "(all: count)")
        page.choose("Workspace", "top_down")
        page.shot(out / "p3-03-count-topdown.png")
        log["p3"] = page.errors


def main(out_dir: str, which) -> int:
    out = Path(out_dir)
    log: dict = {}
    for name in which or ("p1", "p2", "p3"):
        globals()[name](out, log)
    print(json.dumps(log, indent=1))
    (out / "record-log.json").write_text(json.dumps(log, indent=1))
    return 1 if any(v for k, v in log.items() if not k.startswith("p2_levels")) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
