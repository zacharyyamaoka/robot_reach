"""Build the five proposals' sample pages, each with its own (real, off-the-shelf where one exists) tool chain.

    uv run --frozen --project /home/bam/robot_reach --extra viz --with pycollada --with mkdocs-material \
        --with mkdocs-gallery --with jupytext --with nbclient --with nbconvert --with ipykernel --with sybil \
        --with pytest python /home/bam/robot_reach/docs/docs_proposals/build_samples.py [p1 p2 ...]

Writes reports/media/docs-proposals-2026-12-06/<p>/ (gitignored) and <p>/build.json (what ran, how long, the
test result). Heavy compute runs under `taskset -c 2-5,16,17` (the caller's); every server this starts is stopped
by PID before it returns.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MEDIA = ROOT / "reports" / "media" / "docs-proposals-2026-12-06"
ENV = {**os.environ, "PYTHONPATH": f"{HERE}{os.pathsep}{os.environ.get('PYTHONPATH', '')}", "MPLBACKEND": "Agg"}


def run(cmd, cwd=None, env=None, timeout=900) -> dict:
    t = time.perf_counter()
    done = subprocess.run(cmd, cwd=cwd, env=env or ENV, capture_output=True, text=True, timeout=timeout)
    return {"cmd": " ".join(str(c) for c in cmd), "rc": done.returncode, "s": round(time.perf_counter() - t, 1),
            "tail": (done.stdout + done.stderr)[-2500:]}


# WHY Python 3.13 for mkdocs-gallery: 0.10.4 (latest, 2026-12) still calls ast.Str, removed in 3.14, so it cannot
# parse an example on the project's own 3.14 venv (measured here). sphinx-gallery has no such pin.
PY313 = ["uv", "run", "--isolated", "--python", "3.13", "--with-editable", "/home/bam/robot_msgs",
         "--with-editable", "/home/bam/viser-3d-viewer", "--with-editable", f"{ROOT}[viz]",
         "--with", "mkdocs-material", "--with", "mkdocs-gallery", "python"]


def p1() -> dict:
    """mkdocs-material + mkdocs-gallery: the gallery runs every example script while the site builds."""
    src = HERE / "p1_gallery"
    out = MEDIA / "p1"
    gen = src / "docs" / "generated"
    shutil.rmtree(gen, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)
    env = {**ENV, "DOCS_SCENE_DIR": str(gen / "gallery" / "scenes")}
    build = run([*PY313, "-m", "mkdocs", "build", "--strict", "-f", str(src / "mkdocs.yml"), "-d",
                 str(out / "site")], cwd=src, env=env)
    # WHY copy after: the scenes are written while mkdocs-gallery executes the examples, which can be after mkdocs
    # has listed docs/; a copy of the folder into the built site is what a real build hook would do.
    scenes = gen / "gallery" / "scenes"
    if scenes.is_dir():
        shutil.copytree(scenes, out / "site" / "generated" / "gallery" / "scenes", dirs_exist_ok=True)
    # The gate must be able to fail: the same gallery with one example raising must fail `mkdocs build --strict`.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(src, tmp, dirs_exist_ok=True, ignore=shutil.ignore_patterns("generated"))
        ex = Path(tmp) / "examples" / "plot_02_rr_two_answers.py"
        ex.write_text(ex.read_text().replace("print(result.summary()", "raise RuntimeError('mutant')\nprint(result.summary()", 1))
        mutant = run([*PY313, "-m", "mkdocs", "build", "--strict", "-f", str(Path(tmp) / "mkdocs.yml"), "-d",
                      str(Path(tmp) / "site")], cwd=tmp, env={**env, "DOCS_SCENE_DIR": str(Path(tmp) / "scenes")})
    return {"build": build, "mutant": mutant, "page": "site/generated/gallery/plot_02_rr_two_answers/index.html"}


def p2() -> dict:
    """Executed notebooks: jupytext percent .py is the source of truth -> .ipynb -> executed by `pytest --nbmake`
    (the CI test) -> rendered by nbconvert (what Jupyter Book / mkdocs-jupyter / GitHub show). The viewer is viser's
    stock `serializer.show()`: an <iframe srcdoc> in the cell's output, no helper at all."""
    src = HERE / "p2_notebooks"
    out = MEDIA / "p2"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    nb = out / "01_outer_api.ipynb"
    steps = [run([sys.executable, "-m", "jupytext", "--to", "ipynb", "-o", str(nb), str(src / "01_outer_api.py")])]
    # WHY cwd=out: the notebook saves to out/docs_ur5e relative to where it runs; keep that out of the repo tree
    steps.append(run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                      "--ExecutePreprocessor.timeout=600", str(nb)], cwd=out))
    steps.append(run([sys.executable, "-m", "pytest", "-q", "--nbmake", "-p", "no:cacheprovider", str(nb)], cwd=out))
    steps.append(run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", str(nb)], cwd=out))
    shutil.rmtree(out / "out", ignore_errors=True)
    build = {"rc": max(s["rc"] for s in steps), "s": round(sum(s["s"] for s in steps), 1),
             "tail": "\n".join(s["cmd"][-90:] + " -> rc " + str(s["rc"]) + "\n" + s["tail"][-600:] for s in steps)}
    return {"build": build, "steps": steps, "page": "01_outer_api.html", "test": steps[2]}


def p3() -> dict:
    """The family's static builder (Session + shared viser client), tested by pytest over use_cases/*.py."""
    src = HERE / "p3_family"
    out = MEDIA / "p3"
    shutil.rmtree(out, ignore_errors=True)
    env = {**ENV, "PYTHONPATH": f"{src}{os.pathsep}{ENV['PYTHONPATH']}"}
    test = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(src / "test_use_cases.py")],
               cwd=ROOT, env=env)
    build = run([sys.executable, str(src / "build_p3.py"), str(out / "site")], cwd=ROOT, env=env)
    return {"build": build, "test": test, "page": "site/use-cases/01-can-it-reach.html", "serve": "site"}


def p4() -> dict:
    """mkdocs-material Markdown + snippets; the live GUI recorded headlessly (p4_tour/record_tour.py) as mp4 + stills;
    snippets re-run and diffed against their committed .out (test_snapshots.py)."""
    src = HERE / "p4_tour"
    out = MEDIA / "p4"
    raw = MEDIA / "p4_raw"
    shutil.rmtree(out, ignore_errors=True)
    media = src / "docs" / "media"
    media.mkdir(parents=True, exist_ok=True)
    rec = run(["uv", "run", "--script", str(src / "record_tour.py"), str(raw)], cwd=src, env=os.environ.copy()) \
        if not (raw / "tour.webm").exists() or os.environ.get("RERECORD") else {"rc": 0, "s": 0, "cmd": "reused"}
    conv = [run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "7", "-i", str(raw / "tour.webm"), "-vf", "scale=1200:-2",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", "-movflags", "+faststart", "-an",
                 str(media / "tour.mp4")])]
    for name in ("02-clicked", "03-next", "04-config"):
        conv.append(run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw / f"{name}.png"), "-q:v", "4",
                         str(media / f"{name}.jpg")]))
    test = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(src / "test_snapshots.py")], cwd=ROOT)
    # The gate must be able to fail: a snapshot that no longer matches (78 -> 77) must go red.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(src, tmp, dirs_exist_ok=True, ignore=shutil.ignore_patterns("docs"))
        out_file = Path(tmp) / "snippets" / "03_click_a_voxel.out"
        out_file.write_text(out_file.read_text().replace("78 with", "77 with"))
        # WHY ROOT in the copy's path math: test_snapshots resolves the repo root from its own location
        test_copy = Path(tmp) / "test_snapshots.py"
        test_copy.write_text(test_copy.read_text().replace("Path(__file__).resolve().parents[3]", f"Path({str(ROOT)!r})"))
        mutant = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(test_copy)], cwd=ROOT)
    build = run([sys.executable, "-m", "mkdocs", "build", "--strict", "-f", str(src / "mkdocs.yml"), "-d",
                 str(out / "site")], cwd=src)
    shutil.rmtree(media, ignore_errors=True)  # WHY: media is build output; the source tree keeps only text
    return {"build": build, "test": test, "mutant": mutant, "record": rec, "convert": [c["rc"] for c in conv],
            "page": "site/03-click-a-voxel.html"}


def p5() -> dict:
    """Plain Markdown, every python block a doctest (Sybil); the test run writes the viewer scene the page embeds;
    mkdocs-material renders it. One command is both the test and the media build."""
    src = HERE / "p5_tested_md"
    out = MEDIA / "p5"
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(src / "docs" / "scenes", ignore_errors=True)
    env = {k: v for k, v in ENV.items() if k != "DOCS_SCENE_DIR"}
    test = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(src), str(src / "docs")],
               cwd=src, env=env)
    build = run([sys.executable, "-m", "mkdocs", "build", "--strict", "-f", str(src / "mkdocs.yml"), "-d",
                 str(out / "site")], cwd=src)
    shutil.rmtree(src / "docs" / "scenes", ignore_errors=True)  # build output, not source
    # The gate must be able to fail: the same page with one printed number changed (3 -> 4) must go red.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(src / "conftest.py", tmp)
        (Path(tmp) / "docs").mkdir()
        page = (src / "docs" / "03-close-the-chain.md").read_text()
        (Path(tmp) / "docs" / "03.md").write_text(page.replace("\n3\n", "\n4\n", 1))
        mutant = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", tmp, str(Path(tmp) / "docs")],
                     cwd=tmp, env={**env, "DOCS_SCENE_DIR": str(Path(tmp) / "scenes")})
    return {"build": build, "test": test, "mutant": mutant, "page": "site/03-close-the-chain.html"}


STEPS = {"p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5}

if __name__ == "__main__":
    MEDIA.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or list(STEPS):
        info = STEPS[name]()
        (MEDIA / name).mkdir(parents=True, exist_ok=True)
        (MEDIA / name / "build.json").write_text(json.dumps(info, indent=1))
        b = info.get("build", {})
        print(name, "rc", b.get("rc"), f"{b.get('s')} s", flush=True)
        if b.get("rc"):
            print(b.get("tail"))
