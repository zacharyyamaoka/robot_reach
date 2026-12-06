"""Check a built docs site (mkdocs build --strict -> out/docs_site): every example has its page, every page's viewer
scene exists and is a real recording, the shared player is there. Stdlib only; exits 1 with what is wrong.

    python docs/check_built.py out/docs_site

WHY on top of --strict: the build fails when an example raises, but a scene written to the wrong folder, or a page whose
last expression silently stopped returning a scene, would still build green.
"""

from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_SCENE_BYTES = 10_000  # a recording of the viewer with a map in it; an empty scene is ~1 kB


def check(site: Path) -> list[str]:
    problems = []
    player = site / "scenes" / "player.html"
    if not player.is_file() or "__VISER_EMBED_DATA__" not in player.read_text():
        problems.append(f"no shared player at {player}")
    for script in sorted((ROOT / "examples").glob("[0-9]*.py")):
        page = site / "examples" / script.stem / "index.html"
        if not page.is_file():
            problems.append(f"{script.name}: no page at {page.relative_to(site)}")
            continue
        text = page.read_text()
        if "broken_example" in text or "Traceback (most recent call last)" in text:
            problems.append(f"{script.name}: the page shows an error")
        scenes = re.findall(r'class="reach-scene"[^>]*src="([^"]+)"', text)
        if not scenes:
            problems.append(f"{script.name}: no viewer scene on the page")
        for src in scenes:
            name = re.search(r"scene=([\w.-]+)", src.replace("&amp;", "&"))
            if not src.startswith("../../scenes/player.html") or name is None:
                problems.append(f"{script.name}: scene src {src[:80]!r} does not point at the shared player")
                continue
            scene = site / "scenes" / name.group(1)
            if not scene.is_file():
                problems.append(f"{script.name}: {scene.relative_to(site)} missing")
            elif len(base64.b64decode(scene.read_text())) < MIN_SCENE_BYTES:
                problems.append(f"{script.name}: {scene.name} is nearly empty")
    return problems


if __name__ == "__main__":
    site = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "out" / "docs_site")
    found = check(site)
    print("\n".join(found) if found else f"ok: every example page in {site} has its scene")
    sys.exit(1 if found else 0)
