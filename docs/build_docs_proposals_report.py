"""Build the documentation-proposals report: five ways to document robot_reach, each with one sample page actually built.

    uv run --project /home/bam/robot_reach python /home/bam/robot_reach/docs/build_docs_proposals_report.py [--samples] [--shoot]

Writes /home/bam/robot_reach/reports/docs-proposals-2026-12-06.html (text only, committed); media in
reports/media/docs-proposals-2026-12-06/ (gitignored).

- `--samples` rebuilds the five sample pages with their own tool chains (docs/docs_proposals/build_samples.py, run under
  `taskset -c 2-5,16,17`): mkdocs-gallery, executed notebooks, the family's static builder, a recorded GUI tour,
  Sybil-tested Markdown. Each also runs its docs test and a mutant of it that must go red.
- `--shoot` re-captures every page and live scene in headless Chrome (docs/docs_proposals/shoot.py) and the hero video.
- Without flags it only re-renders the report from what is on disk.

WHY (Zach, 2026-12-06 daily note, "Improving the documentation"): "I always like the use case example where we start
with the most trivial thing and work our way up to eventually show the full functionality of the library. I like each
page, 1 use case, the code that runs, and then the viser viewer output (you could embed it on the same page)."
Proposals only: the real docs (site/, README) are not touched. No BAM arm (bam_fb_v2) anywhere: the pages are public.
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "docs" / "docs_proposals"
REPORT = ROOT / "reports" / "docs-proposals-2026-12-06.html"
MEDIA = ROOT / "reports" / "media" / "docs-proposals-2026-12-06"
REL = "media/docs-proposals-2026-12-06"
SAMPLES_CMD = ["taskset", "-c", "2-5,16,17", "uv", "run", "--frozen", "--project", str(ROOT), "--extra", "viz",
               "--with", "pycollada", "--with", "mkdocs-material", "--with", "mkdocs-gallery", "--with", "jupytext",
               "--with", "nbclient", "--with", "nbconvert", "--with", "ipykernel", "--with", "sybil", "--with", "pytest",
               "--with", "nbmake", "--with", "markdown", "--with", "pygments", "python", str(HERE / "build_samples.py")]

# ---------------------------------------------------------------------------------------------------------- content
CRITERIA = [  # (name, weight %, what it measures) — from your note, written before scoring
    ("One use case per page, trivial → full", 25, "your ladder: each page one use case, climbing to the full library"),
    ("Viewer output on the page, live", 20, "the viser output beside the code; orbitable beats a picture"),
    ("Docs can't rot", 20, "every page's code runs in CI and a wrong page goes red (mutation-checked here)"),
    ("Off-the-shelf, little to own", 15, "a maintained doc tool does the work; we write content, not a site generator"),
    ("Consistent with the robot-sdk sites", 10, "robot_trajectories / robotmsgs.com / the robot_reach landing page"),
    ("Effort to a 10-page ladder", 10, "days to write and wire the whole ladder"),
]

P = [
    dict(
        key="p1", name="Example gallery", tool="mkdocs-material + mkdocs-gallery",
        thesis="Each page is ONE runnable script (sphinx-gallery format). The docs build runs it and lays out the "
               "prose, the code, what it printed, its matplotlib figures and — through the script's last expression — "
               "the viewer's live 3-D scene. The gallery index gets a thumbnail per example.",
        ladder_axis="by arm, trivial → full: one joint, then two, then a closed chain, 3-D, 6-DOF, a URDF, a gripper, "
                    "then what you do with the map",
        ladder=["Pendulum: one joint, a circle", "RR: every point has two answers  ◀ built", "Five-bar: an FK that fails",
                "3-joint shoulder: into 3-D, a floor", "UR5e: orientations and workspace levels",
                "IK configurations: shoulder · elbow · wrist", "Any URDF, with meshes", "+ a gripper: reach of the fingers",
                "Named points, poses, regions (coarse bubble, fine region)", "Sample a workspace for a task",
                "Place the base over a belt", "Ready and rest poses", "Draw into your own viser scene"],
        embed="live scene, self-contained player per page (~1.0 MB: viser's 0.8 MB client + a ~140 kB scene), camera baked in",
        test="the docs build IS the test: `mkdocs build --strict` fails when an example raises",
        source="docs/docs_proposals/p1_gallery/examples/plot_02_rr_two_answers.py",
        page="p1/site/generated/gallery/plot_02_rr_two_answers/index.html",
        scene="p1/site/generated/gallery/scenes/02_rr.viser.html",
        shots=[("page.jpg", "The built page (mkdocs-material). Top to bottom: prose, code, Out:, figures, viewer."),
               ("embed-a.jpg", "Its viewer, live in the page: the map coloured by number of IK answers…"),
               ("embed-b.jpg", "…then, on the scene's own timeline, the point clicked and the arm there."),
               ("gallery.jpg", "The gallery index mkdocs-gallery makes, one card per example.")],
        pros=["Exactly your shape: one script = one page = code, output, figures, live viewer, in that order.",
              "Stock tool does the layout, the run, the figure capture, thumbnails and 'download .py / .ipynb' per page.",
              "The viewer needs no plugin: the last expression's `_repr_html_` is captured by the gallery's stock rule.",
              "Every example is also a plain script a user can run, and an .ipynb."],
        cons=["mkdocs-gallery 0.10.4 (latest) still calls `ast.Str`, removed in Python 3.14: it cannot parse an example "
              "on this repo's 3.14 venv (measured). The docs job runs on 3.13 — or switch to sphinx-gallery (Sphinx).",
              "A second site next to the hand-built landing page (or the landing page becomes its home page).",
              "Scenes written during the run are copied into the site after the build (one hook line in a real setup).",
              "viser's ViewCube is drawn at full size in a 480 px frame."],
        effort="~1.5 days for 13 pages (the examples mostly exist in notebooks/ and examples.py); a `ReachResult.embed()` helper.",
        scores=[5, 5, 4, 5, 3, 4],
    ),
    dict(
        key="p2", name="Executed notebooks", tool="jupytext + nbclient/nbmake + nbconvert (or Jupyter Book)",
        thesis="Each page is a notebook. The source of truth is a jupytext `.py` (clean diffs); CI executes it with "
               "`pytest --nbmake`; the executed notebook is the page. The viewer is viser's OWN stock "
               "`get_scene_serializer().show()`: an <iframe srcdoc> in the cell output — zero helper code.",
        ladder_axis="by API layer: the outer API first (analyze → save → load → display, your own pseudo-code), then "
                    "open each call up",
        ladder=["analyze → save → load → display  ◀ built", "What a result holds: cloud, map, joint maps, ranges",
                "An Arm is two functions (pendulum)", "Every IK branch, every code (RR, five-bar)",
                "Orientations and workspace levels (UR5e)", "Joint-space pictures", "From a URDF / RobotDescription",
                "The workspace API: regions and sampling", "Named points, poses, regions", "Placement", "Ready / rest poses",
                "Overlay in your own scene"],
        embed="live scene inline in the notebook output (srcdoc, ~1.3 MB page); no camera control",
        test="`pytest --nbmake` executes every notebook; a cell that raises is red",
        source="docs/docs_proposals/p2_notebooks/01_outer_api.py",
        page="p2/01_outer_api.html",
        scene=None,
        shots=[("page.jpg", "The executed notebook rendered by nbconvert: In / Out, then viser's own inline scene."),
               ("embed-a.jpg", "The scene as viser's stock show() leaves it: default camera, no framing.")],
        pros=["The most stock path of all five: viser ships `serializer.show()` for exactly this; nbmake, jupytext, "
              "nbconvert are standard.", "Users can open any page in Jupyter / Colab and run it.",
              "Mirrors your outer-API pseudo-code exactly on page 1."],
        cons=["srcdoc pages can't take viser's camera URL params: every scene opens at viser's default view.",
              "viser's startup banner lands in the cell output (it did here) unless wrapped.",
              "GitHub's notebook preview strips iframes: on github.com the viewer is missing.",
              "Notebooks pull toward long pages; 'one use case per page' needs discipline, not tooling.",
              "Each page carries its own copy of the 0.8 MB client."],
        effort="~1.5 days (the worked-example notebook already splits into most of these).",
        scores=[4, 4, 4, 5, 2, 4],
    ),
    dict(
        key="p3", name="The family's static site", tool="site/build_site.py + robot_trajectories' Session + robotmsgs.com's shared viser client",
        thesis="Extend the builder the robot-sdk sites already use: each use case is `use_cases/NN_*.py` with "
               "`# %% label | caption` cells; the build runs it statement by statement (one statement, then its own "
               "output — the rhythm you rated on robot_metrics) and writes the page in the landing page's look. One shared "
               "viser client serves every page's scene (`viewer.html?scene=…`, robotmsgs.com's pattern).",
        ladder_axis="by QUESTION, not by arm — and the first three rungs are your new ask (named points / poses / regions)",
        ladder=["Can my arm reach these points and poses?  ◀ built", "Can it reach everywhere in this region? (coarse, then fine)",
                "How big is its workspace, and how good?", "Which IK branch should I use?", "Why can't it reach there?",
                "Give me poses to train / test on", "Where do I bolt it down?", "Where should it wait?",
                "It's my own arm: two functions", "It's a URDF (with a gripper)"],
        embed="live scene through ONE shared 0.8 MB client + a ~200 kB scene per page; needs http (GitHub Pages is), not file://",
        test="pytest runs every use case through the same Session the page is built from",
        source="docs/docs_proposals/p3_family/use_cases/01_can_it_reach_these.py",
        page="p3/site/use-cases/01-can-it-reach.html",
        scene="p3/site/scenes/01.viser.html",
        shots=[("page.jpg", "The built page in the landing page's tokens; the question ladder on the left."),
               ("embed-a.jpg", "Its viewer: the real map plus this page's named points (red = unreachable)…"),
               ("embed-b.jpg", "…then the arm at bin A, walking its answers."),
               ("narrow.jpg", "Phone width: the ladder folds above the page.")],
        pros=["Same machinery and look as robot_trajectories, robotmsgs.com and robot_reach's own landing page; "
              "publishes with the existing gh-pages script.", "One client for the whole site: the lightest pages of the five.",
              "The question ladder lands your named points / poses / regions ask as rungs 1–2.",
              "Statement-then-output is the format you already approved."],
        cons=["Hand-rolled: ~200 lines of builder to own, against your off-the-shelf-first rule (mitigated: it's the "
              "family's existing builder, not a new one).", "The shared player needs http — opening the built file "
              "directly shows no scene (the self-contained player is the fallback).",
              "Rung 1 starts at a UR5e, not a pendulum: 'trivial' means the simplest question, not the simplest arm.",
              "Every statement gets its own box: long cells read busy."],
        effort="~2 days (builder generalised from site/build_site.py, 10 use cases, the named-regions API itself is separate work).",
        scores=[4, 5, 4, 2, 5, 3],
    ),
    dict(
        key="p4", name="Recorded viewer tour", tool="mkdocs-material + pymdownx.snippets + headless-Chrome recordings",
        thesis="Teach the viewer itself. Each page is one thing you DO in the viewer — click a voxel, flip a "
               "configuration, cut the map — shown as a recording of the real live GUI (panels and all), with numbered "
               "steps; the Python twin of the same action is pulled in from a runnable snippet whose output is a "
               "committed snapshot.",
        ladder_axis="by viewer feature, from opening it to the specialist viewers",
        ladder=["Open the gallery", "Colour by, and the legend", "Click a voxel, walk its answers  ◀ built",
                "Cut, blob, FK cloud", "Jog", "Ask here: a box, Compute box, Drop POI", "Joint-space panel",
                "Robot model: URDF meshes", "Placement viewer", "Ready-pose viewer", "Rest explorer"],
        embed="video + stills of the LIVE viewer (the only proposal that shows the panels and real clicks)",
        test="every snippet re-runs and must print its committed .out (snapshot test)",
        source="docs/docs_proposals/p4_tour/docs/03-click-a-voxel.md",
        page="p4/site/03-click-a-voxel.html",
        scene=None,
        video="p4/site/media/tour.mp4",
        shots=[("page.jpg", "The built page: command, the recording, numbered steps with stills, the Python twin and its snapshot."),
               ("still-next.jpg", "A still from the recording at full size: 4 / 156 answers, named configuration."),
               ("still-config.jpg", "After 'elbow: down' off: 78 — the same number the snippet prints.")],
        pros=["Shows what no static scene can: the panels, the counts, the clicks, the Python round trip.",
              "The snippet's output agrees with the GUI (156 → 78 here) and a snapshot test pins it.",
              "Plain Markdown pages: easy to edit."],
        cons=["Recordings need headless Chrome and the live viewer: not rebuildable in CI, so they rot silently when "
              "the GUI changes (only the snippet output is tested).", "Not interactive: a video, not a scene.",
              "GUI text is unreadable at the content column's width (needs zoomed crops or a lightbox).",
              "Heaviest media (~0.7 MB per page) and the slowest pages to author."],
        effort="~2.5 days (11 recordings, crops, captions); re-record on every GUI change.",
        scores=[4, 2, 3, 4, 3, 2],
    ),
    dict(
        key="p5", name="Tested pages", tool="mkdocs-material + Sybil (doctest in Markdown) + scene replays",
        thesis="Pages are plain Markdown whose ```python blocks are doctests: the output printed on the page IS the "
               "assertion (Sybil, a stock pytest plugin, runs them). The page's last doctest records the viewer scene "
               "as an animated replay, so one `pytest` run both checks the page and makes its media.",
        ladder_axis="by YOUR arm, growing: each page adds exactly one thing to an arm you are building",
        ladder=["A pendulum in two functions", "A second joint: IK branches", "Close the chain: an FK that fails  ◀ built",
                "Codes you return: collision, torque", "Into 3-D: orientations", "Swap in a URDF", "Bolt on a gripper: the TCP",
                "Name the places you care about (points, poses, regions)", "Hand it downstream: sample poses",
                "Place it", "Rest it"],
        embed="live animated replay (self-contained player per page, ~1.0 MB), camera baked in",
        test="`pytest` (Sybil) runs every block and compares its printed output; a changed number is red",
        source="docs/docs_proposals/p5_tested_md/docs/03-close-the-chain.md",
        page="p5/site/03-close-the-chain.html",
        scene="p5/site/scenes/03_five_bar.viser.html",
        shots=[("page.jpg", "The built page: doctest blocks with their real output, then the live replay."),
               ("embed-a.jpg", "Its replay: the five-bar's map coloured by number of answers…"),
               ("embed-b.jpg", "…then a point clicked and its assembly branches walked.")],
        pros=["Strongest anti-rot: the numbers on the page are checked, not just 'it ran' (mutant 3 → 4 went red).",
              "Markdown diffs cleanly; no notebook JSON, no builder to own.",
              "The test run produces the media: no separate recording step."],
        cons=["`>>>` style is clunky for long code; multi-line blocks need `...` continuation.",
              "Unstable reprs need ELLIPSIS (the scene's kB size here).",
              "No automatic figure capture: matplotlib figures need an explicit savefig in a block.",
              "A 'build your own arm' journey assumes the reader writes an arm; most users bring a URDF."],
        effort="~1.5 days; converting prose+code to doctests is mechanical.",
        scores=[4, 5, 5, 4, 3, 4],
    ),
]

PROVED = [
    ("Works from file://, offline, in an iframe",
     "viser 1.1.1's `StateSerializer.as_html()` recipe: the stock 0.8 MB client with the scene as base64 in "
     "`window.__VISER_EMBED_DATA__`. Opened from disk in headless Chrome: rendered, 0 console errors, 0 failed requests."),
    ("It is the REAL viewer, not a re-drawing",
     "`ReachViewer(result, port=0)` builds the viewer as `display()` does, then `server.get_scene_serializer()` "
     "snapshots its scene. Scenes are small: 137–158 kB (RR, five-bar, UR5e map + arm)."),
    ("Orbit and zoom work; the GUI panels do not come along",
     "Mouse-drag orbit changed the view (screenshots differ). The serializer drops GUI messages by design, so "
     "panels, sliders and anything that runs Python (click → solve, Compute) need the live viewer — or a video (P4)."),
    ("It can tell a story: a replay on its own timeline",
     "`insert_sleep()` between viewer actions records a loop: 4 s of the whole map, then the scripted click "
     "(`select_nearest`), then each answer for 1.2 s. The player shows a timeline with pause and speed."),
    ("The camera can be framed — but only by URL",
     "The recording holds no camera. viser's client reads `?initialCameraPosition=…&initialCameraLookAt=…` "
     "(verified: two shots, with and without, differ over the whole frame). The self-contained player writes them "
     "into its own URL before boot; a srcdoc iframe (viser's stock `show()`) cannot, so P2's scene sits at the default view."),
    ("A shared client needs http",
     "robotmsgs.com's one-client pattern loads the scene with a synchronous XHR, which Chrome blocks on file://. "
     "Served (as GitHub Pages does) it worked: 200s for client and scene, scene rendered."),
    ("Headless-only artefact",
     "'Software WebGL rendering detected' is viser's toast under SwiftShader; it never shows on a GPU. Hidden in "
     "these captures, as site/record_media.py does."),
]


# ---------------------------------------------------------------------------------------------------------- helpers
def esc(s) -> str:
    return html.escape(str(s))


def build_json(key: str) -> dict:
    f = MEDIA / key / "build.json"
    return json.loads(f.read_text()) if f.exists() else {}


def test_line(key: str) -> str:
    b = build_json(key)
    if not b:
        return "<span class='bad'>not built</span>"
    parts = []
    t = b.get("test") or b.get("build")
    import re

    m = re.search(r"(\d+ passed[^\n]*)", (t or {}).get("tail", ""))
    rc = (t or {}).get("rc")
    label = m.group(1).strip() if m else ("build ok" if rc == 0 else "FAILED")
    parts.append(f"<span class='{'ok' if rc == 0 else 'bad'}'>{esc(label)}</span>")
    mut = b.get("mutant")
    if mut:
        parts.append(f"mutant {'<span class=ok>went red</span>' if mut['rc'] else '<span class=bad>stayed green</span>'}")
    else:
        parts.append("<span class='muted'>no mutant run</span>")
    total = b.get("build", {}).get("s")
    if total is not None:
        parts.append(f"<span class='muted'>build {total} s</span>")
    return " · ".join(parts)


def shoot() -> None:
    """Capture every page and live scene (headless Chrome), the hero video, then JPEGs for the report."""
    raw = MEDIA / "shots"
    raw.mkdir(parents=True, exist_ok=True)
    f = lambda rel: (MEDIA / rel).as_uri()  # noqa: E731
    spec = [
        {"url": f(P[0]["page"]), "png": str(raw / "p1-page.png"), "size": [1280, 900], "wait": 7, "full": True},
        {"url": f(P[0]["scene"]), "png": str(raw / "p1-embed-a.png"), "size": [900, 540], "wait": 1.5},
        {"url": f(P[0]["scene"]), "png": str(raw / "p1-embed-b.png"), "size": [900, 540], "wait": 5.0},
        {"url": f("p1/site/generated/gallery/index.html"), "png": str(raw / "p1-gallery.png"), "size": [1280, 760], "wait": 2},
        {"url": f(P[1]["page"]), "png": str(raw / "p2-page.png"), "size": [1280, 900], "wait": 8, "full": True,
         "element": "iframe", "element_png": str(raw / "p2-embed-a.png")},
        {"serve": str(MEDIA / "p3" / "site"), "url": "{base}/use-cases/01-can-it-reach.html", "png": str(raw / "p3-page.png"),
         "size": [1280, 900], "wait": 8, "full": True},
        {"serve": str(MEDIA / "p3" / "site"), "url": "{base}/use-cases/01-can-it-reach.html", "png": str(raw / "p3-narrow.png"),
         "size": [400, 860], "wait": 3},
        {"url": f(P[2]["scene"]), "png": str(raw / "p3-embed-a.png"), "size": [900, 540], "wait": 1.5},
        {"url": f(P[2]["scene"]), "png": str(raw / "p3-embed-b.png"), "size": [900, 540], "wait": 6.5},
        {"url": f(P[3]["page"]), "png": str(raw / "p4-page.png"), "size": [1280, 900], "wait": 4, "full": True},
        {"url": f(P[4]["page"]), "png": str(raw / "p5-page.png"), "size": [1280, 900], "wait": 7, "full": True},
        {"url": f(P[4]["scene"]), "png": str(raw / "p5-embed-a.png"), "size": [900, 540], "wait": 1.5},
        {"url": f(P[4]["scene"]), "png": str(raw / "p5-embed-b.png"), "size": [900, 540], "wait": 6.5},
        # The hero: the P3 scene playing in a page-sized frame, then dragged to orbit.
        {"url": f(P[2]["scene"]), "png": str(raw / "hero-end.png"), "size": [1120, 630], "wait": 9.5, "orbit": True,
         "video": str(raw / "hero.webm")},
    ]
    (raw / "spec.json").write_text(json.dumps(spec))
    subprocess.run(["uv", "run", "--script", str(HERE / "shoot.py"), str(raw / "spec.json")], check=True)
    from PIL import Image

    def jpg(src: str, dst: Path, max_h: int | None = None, width: int | None = None):
        im = Image.open(raw / src).convert("RGB")
        if max_h and im.height > max_h:
            im = im.crop((0, 0, im.width, max_h))
        if width and im.width > width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, quality=80, optimize=True)

    for p in P:
        k = p["key"]
        jpg(f"{k}-page.png", MEDIA / "report" / f"{k}-page.jpg", max_h=5200, width=1100)
        for tag in ("a", "b"):
            if (raw / f"{k}-embed-{tag}.png").exists():
                jpg(f"{k}-embed-{tag}.png", MEDIA / "report" / f"{k}-embed-{tag}.jpg", width=900)
    jpg("p1-gallery.png", MEDIA / "report" / "p1-gallery.jpg", width=1100)
    jpg("p3-narrow.png", MEDIA / "report" / "p3-narrow.jpg")
    jpg(str(MEDIA / "p4_raw" / "03-next.png"), MEDIA / "report" / "p4-still-next.jpg", width=1200)
    jpg(str(MEDIA / "p4_raw" / "04-config.png"), MEDIA / "report" / "p4-still-config.jpg", width=1200)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.6", "-i", str(raw / "hero.webm"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "28", "-movflags", "+faststart", "-an",
                    str(MEDIA / "report" / "hero.mp4")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.6", "-i", str(raw / "hero.webm"), "-vf",
                    "fps=10,scale=640:-1:flags=lanczos", str(MEDIA / "report" / "hero.gif")], check=True)
    jpg("hero-end.png", MEDIA / "report" / "hero-poster.jpg", width=1120)


SHOT_FILE = {"page.jpg": "{k}-page.jpg", "embed-a.jpg": "{k}-embed-a.jpg", "embed-b.jpg": "{k}-embed-b.jpg",
             "gallery.jpg": "p1-gallery.jpg", "narrow.jpg": "p3-narrow.jpg", "still-next.jpg": "p4-still-next.jpg",
             "still-config.jpg": "p4-still-config.jpg"}


def card(p: dict, rank: int) -> str:
    k = p["key"]
    total = sum(s * w for s, (_, w, _) in zip(p["scores"], CRITERIA)) / 100
    src_path = ROOT / p["source"]
    source = src_path.read_text() if src_path.exists() else "(missing)"
    figs = []
    for fname, cap in p["shots"]:
        img = f"{REL}/report/{SHOT_FILE[fname].format(k=k)}"
        cls = "shot tall" if fname == "page.jpg" else "shot"
        figs.append(f"<figure class='{cls}'><div class='frame'><img src='{img}' alt='{esc(cap)}' loading='lazy'></div>"
                    f"<figcaption>{esc(cap)}</figcaption></figure>")
    live = ""
    if p.get("scene"):
        live = (f"<div class='live' data-src='{REL}/{p['scene']}'><button type='button' class='btn'>▶ Load this page's live "
                f"scene here</button><span class='muted small'>the self-contained player (~1 MB), from disk; drag to orbit</span></div>")
    if p.get("video"):
        live = (f"<video src='{REL}/{p['video']}' controls muted loop playsinline preload='metadata' "
                f"poster='{REL}/report/p4-still-next.jpg' class='vid'></video>")
    ladder = "".join(f"<li class='{'built' if '◀ built' in r else ''}'>{esc(r.replace('  ◀ built', ''))}"
                     f"{' <span class=badge>built</span>' if '◀ built' in r else ''}</li>" for r in p["ladder"])
    pros = "".join(f"<li>{esc(x)}</li>" for x in p["pros"])
    cons = "".join(f"<li>{esc(x)}</li>" for x in p["cons"])
    return f"""
<section class="card" id="{k}">
  <header class="card-h">
    <div><span class="num">{rank}</span><h2>{esc(p['name'])}</h2><div class="tool">{esc(p['tool'])}</div></div>
    <label class="pick"><input type="radio" name="pick" value="{k}"> pick this</label>
  </header>
  <p class="thesis">{esc(p['thesis'])}</p>
  <div class="facts">
    <div><b>Ladder</b><span>{esc(p['ladder_axis'])}</span></div>
    <div><b>Viewer on the page</b><span>{esc(p['embed'])}</span></div>
    <div><b>Docs can't rot</b><span>{esc(p['test'])}</span></div>
    <div><b>Sample, measured</b><span>{test_line(k)}</span></div>
    <div><b>Effort</b><span>{esc(p['effort'])}</span></div>
    <div><b>Weighted score</b><span><b>{total:.2f}</b> / 5</span></div>
  </div>
  <div class="cols">
    <div><h3>The pages</h3><ol class="ladder">{ladder}</ol></div>
    <div><h3>Pros</h3><ul>{pros}</ul><h3>Cons</h3><ul class="cons">{cons}</ul></div>
  </div>
  <h3>The sample page, built and captured</h3>
  {live}
  <div class="shots">{''.join(figs)}</div>
  <p class="small">Open the built page: <a href="{REL}/{p['page']}">{esc(p['page'])}</a>{" (serve it: the shared client needs http — see the fence at the end)" if k == "p3" else ""}
   · source <code>{esc(p['source'])}</code></p>
  <details><summary>The page's source, as it ran</summary><pre class="src">{esc(source)}</pre></details>
  <label class="cm">Comments on {esc(p['name'])}<textarea data-key="{k}" rows="3" placeholder="what to keep, what to change"></textarea></label>
</section>"""


def scores_table() -> str:
    head = "".join(f"<th class='n' title='{esc(why)}'>{esc(n)}<br><span class='muted'>{w} %</span></th>" for n, w, why in CRITERIA)
    rows = []
    best = max(P, key=lambda p: sum(s * w for s, (_, w, _) in zip(p["scores"], CRITERIA)))
    for i, p in enumerate(P, 1):
        total = sum(s * w for s, (_, w, _) in zip(p["scores"], CRITERIA)) / 100
        cells = "".join(f"<td class='n'>{s}</td>" for s in p["scores"])
        mark = " class='best'" if p is best else ""
        rows.append(f"<tr{mark}><td><a href='#{p['key']}'>{i} · {esc(p['name'])}</a></td>{cells}<td class='n'><b>{total:.2f}</b></td></tr>")
    return f"<div class='tw'><table><tr><th>Proposal</th>{head}<th class='n'>Weighted</th></tr>{''.join(rows)}</table></div>"


CSS = """
:root{--bg:#fff;--soft:#f4f6f9;--line:#dde3ea;--text:#14202c;--t2:#425466;--t3:#6b7c8d;--brand:#1f5fa8;--brand-soft:rgba(31,95,168,.09);
--ok:#1e8a4c;--bad:#c2412d;--amber:#b7791f;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0d141c;--soft:#141e29;--line:#253445;--text:#e5ecf3;--t2:#a9b8c7;--t3:#7d8fa1;--brand:#6fb0ff;--brand-soft:rgba(111,176,255,.12);--ok:#4cc27e;--bad:#ff7a66;--amber:#f0b54a}}
:root[data-theme="dark"]{--bg:#0d141c;--soft:#141e29;--line:#253445;--text:#e5ecf3;--t2:#a9b8c7;--t3:#7d8fa1;--brand:#6fb0ff;--brand-soft:rgba(111,176,255,.12);--ok:#4cc27e;--bad:#ff7a66;--amber:#f0b54a}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,'Segoe UI',sans-serif}
main{max-width:1100px;margin:0 auto;padding:28px 16px 80px} a{color:var(--brand)}
h1{font-size:28px;line-height:1.2;margin:0 0 6px} h2{font-size:21px;margin:0} h3{font-size:14px;text-transform:uppercase;letter-spacing:.04em;color:var(--t3);margin:18px 0 6px}
.verdict{font-size:17px;border-left:4px solid var(--brand);padding:10px 14px;background:var(--brand-soft);border-radius:0 8px 8px 0;margin:14px 0}
.muted{color:var(--t3)} .small{font-size:13px} code{font-family:var(--mono);font-size:.9em;background:var(--soft);padding:1px 4px;border-radius:4px}
.ok{color:var(--ok);font-weight:600} .bad{color:var(--bad);font-weight:600}
.hero{margin:18px 0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff}
.hero video{display:block;width:100%;height:auto}
.hero figcaption{padding:8px 12px;font-size:13px;color:#425466;background:#f4f6f9}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.proved{list-style:none;padding:0;margin:0;display:grid;gap:10px}
.proved li{border:1px solid var(--line);border-radius:10px;padding:10px 12px;background:var(--soft)} .proved b{display:block}
.tw{overflow-x:auto} table{border-collapse:collapse;width:100%;font-size:13px} th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:bottom}
td.n,th.n{text-align:center} tr.best td{background:var(--brand-soft)}
.card{border:1px solid var(--line);border-radius:14px;padding:18px;margin:26px 0;background:var(--bg)}
.card-h{display:flex;justify-content:space-between;gap:12px;align-items:flex-start}
.card-h .num{display:inline-grid;place-items:center;width:28px;height:28px;border-radius:50%;background:var(--brand);color:#fff;font-weight:700;margin-right:8px;float:left}
.tool{color:var(--t3);font-size:13px;margin-top:2px}
.pick{white-space:nowrap;border:1px solid var(--line);border-radius:8px;padding:6px 10px;cursor:pointer}
.pick:has(input:checked){border-color:var(--brand);background:var(--brand-soft);font-weight:600}
.thesis{color:var(--t2);margin:12px 0}
.facts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.facts div{background:var(--soft);border-radius:8px;padding:8px 10px;font-size:13px} .facts b{display:block;font-size:12px;color:var(--t3);font-weight:600}
.cols{display:grid;grid-template-columns:1fr 1.2fr;gap:20px}
.ladder{margin:0;padding-left:22px;font-size:14px} .ladder li.built{font-weight:600}
.badge{font-size:11px;background:var(--ok);color:#fff;border-radius:4px;padding:0 5px;font-weight:600}
ul{padding-left:20px;margin:4px 0} .cons li::marker{color:var(--bad)}
.shots{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:8px}
.shot{margin:0} .shot .frame{border:1px solid var(--line);border-radius:8px;overflow:hidden;background:#fff}
.shot.tall{grid-column:1/-1} .shot.tall .frame{max-height:640px;overflow-y:auto}
.shot img{display:block;width:100%;height:auto} figcaption{font-size:12.5px;color:var(--t3);margin-top:4px}
.live{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:6px 0 10px}
.live iframe{width:100%;height:480px;border:1px solid var(--line);border-radius:10px;background:#fff}
.btn{border:1px solid var(--brand);background:var(--brand);color:#fff;border-radius:8px;padding:7px 12px;font-weight:600;cursor:pointer}
.btn.ghost{background:transparent;color:var(--brand)}
.vid{width:100%;border-radius:10px;border:1px solid var(--line);margin:6px 0}
pre.src{background:var(--soft);border:1px solid var(--line);border-radius:8px;padding:10px;overflow-x:auto;font:12.5px/1.45 var(--mono);max-height:520px}
.cm{display:block;margin-top:12px;font-size:13px;color:var(--t3)} textarea{width:100%;margin-top:4px;border:1px solid var(--line);border-radius:8px;padding:8px;font:14px system-ui;background:var(--bg);color:var(--text)}
.packet{border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:var(--soft)}
.fence{font:13px var(--mono);background:#0e1620;color:#e6edf3;border-radius:8px;padding:10px 12px;overflow-x:auto;white-space:pre}
.sticky{position:sticky;bottom:0;background:var(--bg);border-top:1px solid var(--line);padding:10px 16px;display:flex;gap:10px;align-items:center;justify-content:center;flex-wrap:wrap}
@media (max-width:760px){.grid2,.cols,.shots{grid-template-columns:1fr}.facts{grid-template-columns:1fr 1fr}.card-h{flex-direction:column}}
"""

JS = """
(function(){
  const K='docs-proposals-2026-12-06';
  const get=()=>{try{return JSON.parse(localStorage.getItem(K)||'{}')}catch(e){return {}}};
  const put=(s)=>{try{localStorage.setItem(K,JSON.stringify(s))}catch(e){}};
  const s=get();
  document.querySelectorAll('input[name=pick]').forEach(r=>{ if(s.pick===r.value) r.checked=true;
    r.addEventListener('change',()=>{const t=get();t.pick=r.value;put(t)})});
  document.querySelectorAll('textarea[data-key]').forEach(t=>{ t.value=(s.c||{})[t.dataset.key]||'';
    t.addEventListener('input',()=>{const u=get();u.c=u.c||{};u.c[t.dataset.key]=t.value;put(u)})});
  document.querySelectorAll('.live').forEach(box=>{ const b=box.querySelector('button'); if(!b) return;
    b.addEventListener('click',()=>{ const f=document.createElement('iframe'); f.src=box.dataset.src; f.title='live scene';
      box.replaceChildren(f) })});
  document.getElementById('copy').addEventListener('click',()=>{
    const pick=document.querySelector('input[name=pick]:checked');
    let out='Docs proposals (robot_reach, 2026-12-06)\\nPick: '+(pick?pick.closest('.card').querySelector('h2').textContent:'(none)')+'\\n';
    document.querySelectorAll('textarea[data-key]').forEach(t=>{ if(t.value.trim()){
      const c=t.closest('.card'); out+='\\n'+(c?c.querySelector('h2').textContent:'Overall')+': '+t.value.trim()+'\\n'}});
    navigator.clipboard.writeText(out).then(()=>{document.getElementById('copied').textContent='copied — paste it into the chat'},
      ()=>{document.getElementById('copied').textContent=out});
  });
})();
"""


def render() -> Path:
    ranked = sorted(P, key=lambda p: -sum(s * w for s, (_, w, _) in zip(p["scores"], CRITERIA)))
    best, second = ranked[0], ranked[1]
    proved = "".join(f"<li><b>{esc(t)}</b>{esc(d)}</li>" for t, d in PROVED)
    cards = "".join(card(p, i) for i, p in enumerate(P, 1))
    one_liners = "".join(f"<li><a href='#{p['key']}'><b>{esc(p['name'])}</b></a> — {esc(p['tool'])}; ladder {esc(p['ladder_axis'].split(':')[0].split(',')[0])}; "
                         f"{esc(p['embed'].split(';')[0].split('(')[0].strip())}; {test_line(p['key'])}</li>" for p in P)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Docs Proposals</title><style>{CSS}</style></head><body><main>
<div class="muted small">robot_reach · 2026-12-06 · proposals only — site/ and README untouched</div>
<h1>Five ways to document robot_reach, each with one page actually built</h1>
<div class="verdict"><b>Recommendation: {esc(best['name'])}</b> ({esc(best['tool'])}) with the live, self-contained viser
scene on every page — it is your shape exactly (one script → code, output, figures, orbitable viewer) and the doc tool does
the work. Take <b>{esc(second['name'])}</b>'s doctest idea for the pages whose numbers matter, and P4's recordings only
where the GUI itself is the lesson (placement, ready poses). The one catch: mkdocs-gallery needs Python 3.13 for the docs
build (it breaks on 3.14) — or the same model on sphinx-gallery.</div>

<figure class="hero"><video src="{REL}/report/hero.mp4" poster="{REL}/report/hero-poster.jpg" autoplay muted loop playsinline controls></video>
<figcaption>Hero: a docs page's viewer, recorded from the real <code>ReachViewer</code> and played back by viser's own static
client from a file on disk — the UR5e map with a page's named points, then the arm clicked at "bin A" on the scene's own
timeline, then dragged to orbit. No server. (<a href="{REL}/report/hero.gif">GIF</a>)</figcaption></figure>

<h3>The five, in one line each</h3><ol>{one_liners}</ol>

<h3>What I proved about embedding the viser viewer in a page</h3>
<ul class="proved">{proved}</ul>
<p class="small muted">Proof code: <code>docs/docs_proposals/scene_capture.py</code> (record + players + <code>_repr_html_</code>),
<code>docs/docs_proposals/shoot.py</code> (headless Chrome, the headless-viser skill's launch flags). Every screenshot below was
looked at.</p>

<h3>Criteria, then scores</h3>
<p class="small">Criteria and weights come from your daily note; the scores are my judgement after building each sample (1–5).</p>
{scores_table()}

{cards}

<h2 style="margin-top:34px">Decision packet</h2>
<div class="packet">
<p><b>Done and proved:</b> five sample pages built with their real tool chains (paths above); each page's docs test run
(results on each card); for P1, P4 and P5 a mutant of the page was run and the test went red; viser static embedding
proved from file:// and from http, with orbit, replay and camera framing.</p>
<p><b>Decided for you:</b> the samples' rungs (RR for P1, outer API for P2, named points for P3, click-a-voxel for P4,
five-bar for P5) so the five together also show the ladder; the docs build on Python 3.13 for mkdocs-gallery (undo:
switch the sample to sphinx-gallery); the scene camera framed at 1× the workspace extent instead of the house rig's
home (undo: <code>distance=</code> in <code>record()</code>).</p>
<p><b>Left / next:</b> once you pick, the real docs: the helper becomes <code>ReachResult.embed()</code> (record + player,
~60 lines from scene_capture.py), the ladder's pages are written, and the docs job joins CI. The named points / poses /
regions API (your other ask today) is separate work; P3's ladder and P1's rung 9 assume it lands.</p>
<p><b>Needs you:</b> the pick — the radio on each card — and anything you want different in its ladder.</p>
<p><b>Did not do:</b> touch site/, .github/, robot-sdk.toml or README (another agent is deploying them); use bam_fb_v2 in
any sample (public pages).</p>
<label class="cm">Overall comments<textarea data-key="overall" rows="3"></textarea></label>
</div>
<h3>Serve proposal 3's sample (its shared client needs http)</h3>
<div class="fence">python3 -m http.server 8765 --bind 127.0.0.1 --directory {esc(MEDIA / 'p3' / 'site')}</div>
<p class="small muted">then open http://127.0.0.1:8765/use-cases/01-can-it-reach.html</p>
</main>
<div class="sticky"><button id="copy" class="btn">Copy my pick + comments</button><span id="copied" class="muted small">saved in this browser as you type</span></div>
<script>{JS}</script></body></html>"""
    REPORT.write_text(page)
    return REPORT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", action="store_true", help="rebuild the five sample pages (and their tests)")
    ap.add_argument("--shoot", action="store_true", help="re-capture pages, scenes and the hero in headless Chrome")
    a = ap.parse_args()
    if a.samples:
        subprocess.run(SAMPLES_CMD, cwd=ROOT, check=True)
    if a.shoot:
        shoot()
    print(render())


if __name__ == "__main__":
    sys.exit(main())
