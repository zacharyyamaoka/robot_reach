"""Publish the landing page (site/) to the gh-pages branch (GitHub Pages serves it) and push it.

    python3 /home/bam/robot_reach/site/publish_pages.py                 # after site/build_site.py (its docstring has the build)
    python3 /home/bam/robot_reach/site/publish_pages.py --docs out/docs_site   # also replace docs/ with a local docs build

Live: https://zacharyyamaoka.github.io/robot_reach/ (landing) and https://zacharyyamaoka.github.io/robot_reach/docs/ (the
example gallery, mkdocs.yml).

WHY a branch of its own (robot_trajectories' and robot_metrics' pattern): the page is built from a local recording of the
viser viewers in headless Chrome, which CI cannot do; the build is committed as it is. The commit is made with a temporary
index (never the shared one, peers share it) and never touches the working tree: one new commit on top of gh-pages, named
after the main commit it was built from.

WHY two owners of one branch: the docs under docs/ ARE built in CI (.github/workflows/docs.yml deploys them on every push
to main), the landing page is not. So this script keeps gh-pages' docs/ exactly as it is on origin (unless `--docs` hands
it a fresh build), and builds on origin's gh-pages tip, so neither publisher overwrites the other.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
BRANCH = "gh-pages"
DOCS = "docs"  # the docs' folder on gh-pages (owned by .github/workflows/docs.yml)
# WHY a list, not the whole folder: site/ also holds the builder scripts and a __pycache__; only the page and what it links go out
PUBLISHED = ("index.html", "media", "reach_worked_example.ipynb", "reach_worked_example.py", "quickstart.py")


def git(*args: str, env: dict | None = None) -> str:
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, env=env)
    if done.returncode:
        raise SystemExit(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def main() -> None:
    if not (SITE / "index.html").is_file():
        raise SystemExit(f"nothing to publish: build it first ({SITE / 'index.html'} is missing)")
    docs_build = None
    if "--docs" in sys.argv:
        docs_build = Path(sys.argv[sys.argv.index("--docs") + 1]).resolve()
        if not (docs_build / "index.html").is_file():
            raise SystemExit(f"--docs {docs_build}: no index.html there (build it: mkdocs build --strict)")
    source = git("rev-parse", "--short", "HEAD")
    dirty = git("status", "--porcelain", "--", "src", "site", "docs", "notebooks", "examples", "pyproject.toml")
    git("fetch", "-q", "origin", f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}")
    parent = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "-q", "--verify", f"refs/remotes/origin/{BRANCH}"],
                            capture_output=True, text=True).stdout.strip()
    with tempfile.TemporaryDirectory() as scratch:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(scratch) / "index")}
        (Path(scratch) / ".nojekyll").write_text("")  # GitHub Pages' Jekyll would drop folders that start with "_"
        git("--work-tree", str(SITE), "add", "--force", "--", *PUBLISHED, env=env)
        git("--work-tree", scratch, "add", "--force", "--", ".nojekyll", env=env)
        if docs_build is not None:
            blob_env = {**env, "GIT_INDEX_FILE": str(Path(scratch) / "docs_index")}
            git("--work-tree", str(docs_build), "add", "--force", "--", ".", env=blob_env)
            git("read-tree", "--prefix", f"{DOCS}/", git("write-tree", env=blob_env), env=env)
        elif parent and git("ls-tree", "--name-only", parent, f"{DOCS}"):
            git("read-tree", "--prefix", f"{DOCS}/", f"{parent}:{DOCS}", env=env)  # keep what CI deployed
        tree = git("write-tree", env=env)
    if parent and git("rev-parse", f"{parent}^{{tree}}") == tree:
        print(f"{BRANCH} already holds this build ({parent[:9]})")
        return
    message = f"site: built from main {source}" + (" (with uncommitted changes)" if dirty else "") + \
        (" + docs from a local build" if docs_build is not None else "")
    commit = git("commit-tree", tree, *(["-p", parent] if parent else []), "-m", message)
    git("update-ref", f"refs/heads/{BRANCH}", commit)
    print(f"{BRANCH} -> {commit[:9]}: {message}")
    if "--no-push" not in sys.argv:
        print(git("push", "origin", f"{BRANCH}:{BRANCH}"))


if __name__ == "__main__":
    main()
