"""Proposal 3's sample page: the robot-sdk family's own static builder (robot_trajectories' Session: one statement,
then its own output; robotmsgs.com's ONE shared viser client loading `?scene=`), the landing page's look (PT_CSS and
`code()` imported from site/build_site.py, read-only), deployed the way site/ already is (gh-pages).

    (called by docs/docs_proposals/build_samples.py p3)

A use case is `use_cases/NN_slug.py`: a docstring (title + intro) and `# %% label | caption` cells. The ladder is
a list of QUESTIONS, not of arms: the one built here is rung 1; the others are listed so the page shows where it sits.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / "site")]

from build_site import PT_CSS, code  # noqa: E402  the landing page's tokens + highlighter, imported not copied
from scene_capture import record, shared_player_html  # noqa: E402
from session import Session  # noqa: E402
from test_use_cases import CASES, cells  # noqa: E402

LADDER = [
    ("01", "Can my arm reach these points and poses?", "named points · a named pose · exact IK"),
    ("02", "Can it reach everywhere in this region?", "a named region: coarse bubble, then fine sampling inside it"),
    ("03", "How big is its workspace, and how good?", "reachable ⊃ top down ⊃ hemisphere ⊃ dexterous"),
    ("04", "Which IK branch should I use?", "configurations: shoulder · elbow · wrist"),
    ("05", "Why can't it reach there?", "the codes: limits, collision, torque, singular"),
    ("06", "Give me poses to train / test on", "ws.top_down.inside(belt).sample(...)"),
    ("07", "Where do I bolt it down?", "placement: base pose that covers a box"),
    ("08", "Where should it wait?", "ready / rest poses by a weighted sum"),
    ("09", "It's my own arm: two functions", "rr.Arm(fk=, ik=) from a pendulum up"),
    ("10", "It's a URDF (with a gripper)", "arm_from_urdf · TCP on the fingers"),
]

PAGE_CSS = """
body{margin:0;background:var(--pt-bg);color:var(--pt-text);font:15px/1.6 var(--pt-font-base)}
.wrap{display:grid;grid-template-columns:260px minmax(0,1fr);gap:32px;max-width:1200px;margin:0 auto;padding:28px 20px}
.ladder{position:sticky;top:20px;align-self:start;font-size:13px}
.ladder ol{list-style:none;padding:0;margin:8px 0}
.ladder li{padding:6px 8px;border-radius:8px;color:var(--pt-text-3)}
.ladder li b{color:var(--pt-text-2);font-weight:600;display:block}
.ladder li.on{background:var(--pt-brand-soft)} .ladder li.on b{color:var(--pt-brand)}
h1{font:700 30px/1.2 var(--pt-font-display);letter-spacing:-.02em;margin:0 0 8px}
.intro{color:var(--pt-text-2);max-width:72ch}
.cell{margin:26px 0} .cell h2{font:600 18px var(--pt-font-display);margin:0 0 2px} .cap{color:var(--pt-text-3);margin:0 0 10px}
.stmt .code{margin:0;border-radius:8px 8px 0 0}
.code{background:var(--pt-bg-soft);border:1px solid var(--pt-line);border-radius:8px;position:relative}
.code pre{margin:0;padding:10px 14px;overflow-x:auto;font:13px/1.5 var(--pt-font-mono)} .code .lang{display:none}
.out{margin:0 0 10px;padding:8px 14px;border:1px solid var(--pt-line);border-top:0;border-radius:0 0 8px 8px;
 background:var(--pt-accent-soft);font:12.5px/1.5 var(--pt-font-mono);white-space:pre-wrap;color:var(--pt-text-2)}
.stmt.noout .code{border-radius:8px;margin-bottom:10px} .gap{height:8px}
.viewer iframe{width:100%;height:520px;border:1px solid var(--pt-line);border-radius:12px;background:#fff}
.muted{color:var(--pt-text-3);font-size:13px}
.k{color:var(--c-kw)} .s,.s1,.s2{color:var(--c-str)} .mi,.mf{color:var(--c-num)} .c1{color:var(--c-com)} .nf,.nb{color:var(--c-fn)}
.kn,.kc,.ow{color:var(--c-kw)}
@media (max-width:800px){.wrap{grid-template-columns:1fr}.ladder{position:static}}
"""


def esc(s) -> str:
    return html.escape(str(s))


def build(out: Path) -> dict:
    case = CASES[0]
    doc = case.read_text().split('"""')[1].strip().split("\n", 1)
    title, intro = doc[0].strip(), doc[1].strip() if len(doc) > 1 else ""
    session = Session({})
    for label, caption, src in cells(case):
        session.cell(label, caption, src)
    ns = session.namespace

    # The viewer: the REAL ReachViewer scene of this result, plus this page's named points (green = some level holds,
    # red = unreachable), the arm clicked at bin A walking its first answers.
    def points_overlay(scene):
        for name, xyz in ns["points"].items():
            ok = bool(ns["ws"].reachable.contains(xyz)[0])
            scene.add_icosphere(f"/doc/points/{name.replace(' ', '_')}", radius=0.035, position=tuple(map(float, xyz)),
                                color=(30, 160, 80) if ok else (214, 64, 43))
            scene.add_label(f"/doc/labels/{name.replace(' ', '_')}", name, position=(xyz[0], xyz[1], xyz[2] + 0.08))

    scenes = out / "scenes"
    info = record(ns["result"], scenes / "01.viser", select=ns["points"]["bin A"], walk=4, extra=points_overlay,
                  distance=1.1)
    (out / "viser").mkdir(parents=True, exist_ok=True)
    (out / "viser" / "viewer.html").write_text(shared_player_html())
    src = f"../viser/viewer.html?scene=../scenes/01.viser.b64&{info['camera'].lstrip('?')}"

    blocks = []
    for cell in session.cells:
        stmts = []
        for st in cell["statements"]:
            gap = '<div class="gap"></div>' if st["gap_before"] else ""
            if st["output"]:
                stmts.append(f'{gap}<div class="stmt">{code(st["code"])}<pre class="out">{esc(st["output"])}</pre></div>')
            else:
                stmts.append(f'{gap}<div class="stmt noout">{code(st["code"])}</div>')
        blocks.append(f'<section class="cell"><h2>{esc(cell["label"])}</h2><p class="cap">{esc(cell["caption"])}'
                      f' <span class="muted">· ran in {cell["seconds"]} s</span></p>{"".join(stmts)}</section>')
    ladder = "".join(f'<li class="{"on" if n == "01" else ""}"><b>{n} · {esc(q)}</b>{esc(sub)}</li>' for n, q, sub in LADDER)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reach points and poses</title><style>{PT_CSS}{PAGE_CSS}</style></head><body>
<div class="wrap"><nav class="ladder"><div class="muted">robot_reach · use cases</div><ol>{ladder}</ol></nav>
<main><h1>{esc(title)}</h1><p class="intro">{esc(intro)}</p>{"".join(blocks)}
<section class="cell viewer"><h2>The viewer</h2><p class="cap">The real viewer's 3-D scene for this result, with this page's
points (green reachable, red not). The timeline clicks bin A and walks its first answers. Live:
<code>rr.load("out/ur5e").display()</code></p><iframe src="{esc(src)}" title="viewer"></iframe></section></main></div>
</body></html>"""
    (out / "use-cases").mkdir(parents=True, exist_ok=True)
    (out / "use-cases" / "01-can-it-reach.html").write_text(page)
    return {"scene": info, "cells": len(session.cells), "transcript": session.transcript()}


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1])), indent=1)[:2000])
