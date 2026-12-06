# robot_reach as a stable sub-assembly: the 5 things left (2026-12-06)

**Verdict: about 70 % there.** The engineering is sound: 167 tests pass, CI is green on 3.11–3.13, the runtime
dependencies really are numpy + robot_msgs, and robot_sdk's contract check passes. What is missing is the *stable*
part. There is no frozen API (no PEP, no contract test), it has never been released (PyPI 404, no tag), and an
outside `uv` install only works on this machine. A "stable" sibling has all three: robot_msgs has PyPI 0.3.2, tags,
`tests/test_contract.py` and "strict semver: additive only", and robot_trajectories has `docs/peps/0001-api-shape.md` +
`tests/test_contract.py`.

Measured on main @ `4cf93b1`, 2026-12-06:

| Check | Result |
|---|---|
| `taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach pytest -q` | **167 passed**, 9 warnings (viser closed-connection), 219 s |
| `gh run list -R zacharyyamaoka/robot_reach` | last 10 `test` runs green; one red on 12-04 (`math.fma` on 3.11, fixed in `4f03ae8`) |
| `python -m tools.sdk_graph check` (robot_sdk) | robot_reach **pass** (declaration + core); landing **warn**: "README does not link to it" |
| `https://pypi.org/pypi/robot-reach/json` | **404**. `git tag` is empty. The `publish` workflow has never run, and the only repo environment is `github-pages` |
| Wheel built with `--no-sources` + only PyPI deps (numpy, robot-msgs 0.3.2): import all 27 modules | **all import**; no matplotlib / viser / trimesh pulled in |
| `uv pip install "robot-reach @ git+https://github.com/zacharyyamaoka/robot_reach"` in a clean venv | "succeeds" by resolving robot-msgs to `…#subdirectory=../../../../../../bam_ws/src/core/robot_msgs`: **only works on this box** |
| TODO / FIXME in `src/` | none |

---

## 1. Freeze the public API: a PEP and a contract test (barrier for everything below)

- **Missing:**
  - `docs/api.md:1` is titled "what exists today". There is no `docs/peps/` and no `tests/test_contract.py`, though both siblings have one.
  - `__init__.py` exports 26 names. The package is 15.4 k lines in 30 modules, and `ready`, `rest`, `goals`, `placement`, `mounting`, `urdf` and `pick_viewer` are reached by module path, so nothing says which of them is public.
  - It has **two ready-pose solvers**: `rest.py` + `goals.py` (gate-then-score, 1 756 lines) and `ready.py` (weighted sum, 698 lines, Zach's 12-01 framing). `ready.py:67` imports `goals`' helpers. `robot-sdk.toml:8` still advertises `goals.solve` and does not mention `ready.ready_poses`.
  - Zach's 12-06 daily note asks for `import robot_reach as reach` instead of `rr`, and starts "Instead of calling it an arm, lets …" (unfinished).
  - Real consumers already import it through editable paths with no version pin: arm_motion_bench (`pyproject.toml:42`), bam_rack_twin `pick_ik.py`, and bam_cad_descriptions tests.
- **Done when:**
  - `docs/peps/0001-api-shape.md` is accepted. It lists the outer API (RobotDescription/URDF → `Arm` → `analyze` → `ReachResult` → `ReachableWorkspace` → `PoseSamples` → ready poses → `NamedPose`), what is public and what is internal.
  - `tests/test_contract.py` asserts that the public names exist with their signatures, so a rename turns it red.
  - There is one ready-pose entry point. The other is folded in or deleted.
  - `robot-sdk.toml` summary matches the PEP.
  - The point-sets proposal (in flight) is merged into the PEP, not added after it.
- **Effort:** ~1 day (PEP + contract test ½ day, consolidating the ready solvers ½ day).
- **Needs Zach:** yes, three naming/scope calls. My recommendations:
  - `reach` as the documented alias.
  - Keep the `Arm` name until he finishes that sentence.
  - `ready.py` survives, `goals.py`/`rest.py` become its internals.

## 2. Release it to PyPI: the first tag after the freeze

- **Missing:**
  - PyPI returns 404 and there are no tags, but robot_sdk's metapackage pins `robot-reach~=0.1.0` (`robot_sdk/pyproject.toml:26`) and `robot-sdk.toml [links] pypi` points at that 404.
  - `.github/workflows/publish.yml` is ready (trusted publishing, tests first) but has never run.
  - The sdist is **8.9 MB**: it ships `site/media/*.mp4`, `hero.gif` (2.5 MB), `reports/`, `uv.lock`, and even the untracked `docs/docs_proposals/`. The wheel is fine at 281 KB with the C++ twin sources inside.
  - `0.1.0` is the 11-22 version string; 60 commits of API have landed since.
- **Done when:**
  - `pip index versions robot-reach` shows the release.
  - A `v0.2.0` tag exists, with a green `publish` run.
  - The sdist is under 2 MB (`[tool.hatch.build.targets.sdist] include = ["src", "tests", "README.md", "LICENSE"]`).
  - `uvx twine check dist/*` passes.
  - A `CHANGELOG.md` starts at 0.2.0 and states the semver rule (as robot_msgs does).
- **Effort:** 1–2 h once item 1 lands.
- **Needs Zach:** yes, the one PyPI step only he can do. Add the pending publisher (row 7 of `/home/bam/robot_sdk/reports/pypi-publishers-2026-11-23.html`: robot-reach / zacharyyamaoka / robot_reach / publish.yml / pypi). The same page covers robot_trajectories and the others, none of which are on PyPI yet either. My recommendation for the version: **0.2.0**.

## 3. An outside install works: no `/home/bam` in what ships or what the README tells a stranger to run

- **Missing:**
  - `pyproject.toml:46-48` `[tool.uv.sources]` uses absolute `/home/bam/...` paths. uv applies them to a `git+` install, as measured above, so it breaks on any other machine.
  - `src/robot_reach/examples.py:26` `GALLERY = Path("/home/bam/robotdescription-website/gallery/data")`, so the URDF gallery arms are missing off-box (the env override exists but is undocumented to outsiders).
  - README has 9 `/home/bam` commands, the site 5, and neither has a `pip install robot-reach` line.
- **Done when:**
  - A CI job in a clean runner does `pip install robot-reach` (or the wheel), runs `python -m robot_reach examples --arm ur5e --help`-level smoke and the quickstart from the README. It passes with no local checkouts.
  - `uv pip install git+…` either works or the README says to use PyPI.
  - `grep -rn /home/bam src/ README.md` is empty, except in `WHY` comments.
  - The gallery URDFs are fetched (or skipped with a one-line reason) when the path is absent.
- **Effort:** ½ day.
- **Needs Zach:** no. The absolute-path convention is shared on purpose with robot_trajectories / arm_motion_bench (their `WHY` comments), so keep it for local dev and prove the outside path in CI instead of deleting it.

## 4. Saved results that stay readable: one schema convention and committed old-version fixtures

- **Missing:**
  - There are 8 schema strings in three spellings: `robot_reach.result.v3` (`analyze.py:28`), `robot_reach.reach_map.v2` (`reach.py:35`), `robot_reach.region.v1` / `pose_sampler.v1` (`workspace.py:46-47`), `robot_reach.ready/3` (`ready.py:82`), `robot_reach/rest-solutions/1` (`goals.py:900`) and `robot_reach/plane_map/1` (`mounting.py:39`).
  - Back-compat readers exist for result v1–v3 and reach_map v1–v2. Only one is tested, by rewriting a fresh file's header to `result.v2` (`tests/test_feedback_1123b.py:113`). No file saved by an older version is committed.
  - `ready/3`, `plane_map/1` and `rest-solutions/1` refuse any other version outright, so a downstream `.ready.npz` dies on the next bump.
  - Consumers (bam_rack_twin, arm_motion_bench) hold saved results across releases.
- **Done when:**
  - Every format uses one spelling.
  - `tests/fixtures/saved/<schema>/` has a small real file per readable version, loaded by a test that fails if a reader is dropped.
  - The PEP (item 1) lists every on-disk format and its "readable from" range.
- **Effort:** ½ day.
- **Needs Zach:** no.

## 5. Docs a stranger (or Zach in a year) reads at a glance: land the in-flight proposals and keep them executed

- **Missing:**
  - Zach's 12-06 wish list asks for "Good Documentation … in 1 years time … understand exactly what I can/cannot do", plus a system block diagram + pseudocode. The use-case-ladder proposals and the landing-page diagram are **in flight**.
  - What must still follow:
    - Pick one proposal and land it.
    - Run every page's code in CI. `test.yml` runs only pytest; `notebooks/reach_worked_example.py` and the site's quickstart are not executed there.
    - Add a "can / cannot" table on the home page.
    - README still opens "BAM Reach v2" and is 425 lines.
  - sdk_graph's landing check warns because README line 3 writes the URL as `**https://…/robot_reach/**`, and the matcher (`robot_sdk/tools/sdk_graph/landing.py:109`) does not accept `*` after the URL. Fix the matcher; every bold-linked repo has the same false warn.
- **Done when:**
  - `python -m tools.sdk_graph check --online` shows robot_reach landing **pass**.
  - A CI step executes each docs page's code and fails on a mismatch.
  - The home page answers "what can/can't it do" above the fold, with the block diagram.
- **Effort:** ½–1 day after the docs pick.
- **Needs Zach:** only the pick between the docs proposals (already asked in that report).

---

## Considered and not needed for "stable"

- **More tests / coverage.** 167 tests, every module but `blobs.py` (67 lines) is imported by a test, and there are FK-checked samples and a C++ parity fixture. Not the gap.
- **CI matrix or runtime-dependency work.** CI is green on 3.11/3.12/3.13 against PyPI robot-msgs 0.3.2 (`--no-sources`). A wheel install pulls no extras. Already done.
- **robot_msgs PyPI lag** (main 0.22.0, PyPI 0.3.2). That is robot_msgs' release, not this one; robot_reach passes against 0.3.2.
- **viser-3d-viewer on PyPI.** It is a dev-only group with a plain-viser fallback, so it does not block a robot_reach release.
- **Point sets, reach-map comparison, viewer latency, hero re-record.** These are features or polish, and in flight elsewhere. Point sets only matter here because they must enter the PEP *before* the freeze (item 1).
- **Splitting placement / mounting / pick_viewer into their own repos.** They import only `sampling` / `codes`, so they are cheap to keep. The PEP marking them public-or-internal is enough.
- **Performance work.** The first gallery launch is ~1 min, which is fine for an offline analysis.
