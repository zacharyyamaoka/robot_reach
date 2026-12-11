# robot_reach — working notes for Claude Code

BAM Reach v2 (project note: ~/zach_brain/PROJECT - BAM Reach.md). Read README.md first.

- Runtime deps stay numpy + robot_msgs + robot_geometry_utils. viser / matplotlib are extras, imported lazily.
  WHY (Zach, 2026-12-06: "Pure numpy things with typed boundaries… the right package name is like robot_geometry_utils…
  The type name tells you what it is; the backend is free to change"): the generators and the PositionSet /
  OrientationSet types moved to packages/robot_geometry_utils in this repo (its own distribution, numpy only); robot_reach re-exports both types.
- Placement, mounting, ready / rest / goals, pick_viewer and camera_view are add-ons in their own repos
  (/home/bam/robot_placement, /home/bam/robot_ready_pose). WHY (Zach, 2026-12-06: "robot reach can stand by itself; the
  ready pose solvers are an add-on"; "agreed this is scope creep, remove it from this package"): they import robot_reach,
  robot_reach NEVER imports them (`_moved.py` only names where they went). Don't add consumer features back here.
- The `Arm` contract (arm.py docstring) is the API: batched FK/IK, every IK branch, a `Code` each. Changing it is a barrier: land it alone.
- The library re-checks every IK claim (limits, FK round trip, collision, torque, singular). Never trust a solver's OK.
- Saved results are pickle-free (`*.reach.npz`, `result.json`); bump the schema string when the layout changes.
- overlay.py must keep working on viser 1.0.16 AND 1.1.1: no viser imports, only calls present in both.
- Angles shown to humans in degrees; data in radians, SI.
- Verify viewer changes with the headless-viser skill (real browser), not only tests/test_viewer.py.
- Docs = `mkdocs.yml` + `examples/NN_*.py` (mkdocs-gallery): one runnable script per page, executed by every build
  (CI: .github/workflows/docs.yml, Python 3.13; it deploys to gh-pages docs/ on main). A page's last line is
  `robot_reach.embed.embed(...)`: the REAL viewer's scene recorded, never a re-drawing. Build locally:
  `uv run --isolated --python 3.13 --with "robot-msgs @ git+https://github.com/zacharyyamaoka/robot_msgs@main" --with-editable packages/robot_geometry_utils --with-editable ".[docs]" mkdocs build --strict`.
  WHY (docs proposal P1, accepted 2026-12-06): "each page 1 use case, the code that runs, then the viser viewer output".
- Host: when the robot loop is live, ≤2 worker processes, `taskset -c 2-5,16,17`.
- Arm-specific adapters (bam_fb_v2: bam_ws `docs/robot_reach_bam_fb_v2/`) live with the arm, never here.
- `packages/robot_geometry_utils/` is its own distribution (own pyproject, tests: `pytest packages/robot_geometry_utils/tests`),
  kept here only because robot_reach is public and needs it installable. WHY (2026-12-06): its separate repo was private.
  It must never import robot_reach (its purity test). Own repo later: `git subtree split --prefix=packages/robot_geometry_utils`.

@AGENTS.md
