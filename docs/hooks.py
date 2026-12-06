"""mkdocs hooks for the docs (mkdocs.yml `hooks:`): where the examples' viewer scenes go, the shared player, and the two
pages filled from one source each (the API reference from docs/api.md, the diagram from site/system_diagram.py).

WHY the environment is set at import, not in on_config: mkdocs-gallery executes the examples from its own on_config,
and hooks load before any plugin event runs; robot_reach.embed reads these two variables when a scene is recorded.
"""

from __future__ import annotations

import html
import importlib.util
import os
import re
import shutil
import sys
from pathlib import Path

from mkdocs.exceptions import PluginError

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "out" / "docs_scenes"  # gitignored; kept across builds (mkdocs-gallery may skip an unchanged example)
GITHUB = "https://github.com/zacharyyamaoka/robot_reach/blob/main/"

os.environ.setdefault("ROBOT_REACH_EMBED_DIR", str(SCENES))
# an example page is served at examples/<name>/, the scenes and their one shared player at scenes/
os.environ.setdefault("ROBOT_REACH_EMBED_URL", "../../scenes")
os.environ.setdefault("MPLBACKEND", "Agg")


def _system_diagram():
    spec = importlib.util.spec_from_file_location("system_diagram", ROOT / "site" / "system_diagram.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["system_diagram"] = mod  # WHY: its dataclasses resolve their annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def _api_markdown() -> str:
    """docs/api.md (the one source), its repo-relative links pointed at GitHub so they resolve on the site."""
    text = (ROOT / "docs" / "api.md").read_text()

    def link(m: re.Match) -> str:
        target = m.group(2)
        if re.match(r"^[a-z]+:|^#", target):
            return m.group(0)
        resolved = os.path.normpath(os.path.join("docs", target))
        return f"]({GITHUB}{resolved})"

    text = re.sub(r"\]\(((\S+?))\)", link, text)
    return text.split("\n", 1)[1] if text.startswith("# ") else text  # the page's own title stays


def _diagram_html() -> str:
    sd = _system_diagram()
    problems = sd.check()
    if problems:
        raise PluginError("the system diagram names something the package does not have:\n" + "\n".join(problems))

    def code(text: str) -> str:
        return f'<pre class="sd-code"><code>{html.escape(text)}</code></pre>'

    return (f"<style>{sd.CSS}</style>\n<div class=\"sd-page\" markdown=\"0\">{sd.key_html()}{sd.figure_html(sd.OUTER)}"
            f"<h3 class=\"sd-h\">The same, as Python, top to bottom</h3>{code(sd.pseudo_code(sd.OUTER))}"
            f"<h3 class=\"sd-h\">One level in: what <code>analyze()</code> does</h3>"
            f"<p>The four steps in <code>analyze.py</code>, in order, with its own variable names. Every IK answer is "
            f"re-checked before it counts; the result is plain arrays that <code>.save()</code> writes.</p>"
            f"{sd.figure_html(sd.INNER)}{code(sd.pseudo_code(sd.INNER))}</div>")


def on_page_markdown(markdown: str, page, config, files) -> str:
    if "<!-- robot_reach:api -->" in markdown:
        markdown = markdown.replace("<!-- robot_reach:api -->", _api_markdown())
    if "<!-- robot_reach:diagram -->" in markdown:
        markdown = markdown.replace("<!-- robot_reach:diagram -->", _diagram_html())
    return markdown


def on_post_build(config) -> None:
    """Every recorded scene + ONE copy of viser's client into <site>/scenes/. WHY after the build: the scenes are
    written while mkdocs-gallery runs the examples, outside docs_dir, so mkdocs never lists them as pages."""
    from robot_reach.embed import write_player

    out = Path(config["site_dir"]) / "scenes"
    out.mkdir(parents=True, exist_ok=True)
    write_player(out)
    for scene in sorted(SCENES.glob("*.b64")):
        shutil.copy2(scene, out / scene.name)
    # GitHub Pages' legacy (Jekyll) build would drop folders that start with "_"
    (Path(config["site_dir"]) / ".nojekyll").write_text("")
