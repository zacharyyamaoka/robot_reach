"""
12 · Saving and loading: plain files, readable forever
======================================================

An analysis is computed once and kept. `result.save(folder)` writes `result.json` and a few `.npz` arrays: no pickle,
readable without this library (numpy + json are enough). `reach.load(folder)` reads it back and rebuilds the arm from
the factory recorded in result.json, so the loaded result can still solve IK and open the viewer. Every file carries a
schema string `robot_reach.<kind>.v<N>`; older versions are upgraded on load, newer ones refused, never guessed.
"""

# %%
# Save
# ----
import json
import tempfile
from pathlib import Path

import numpy as np

import robot_reach as reach
from robot_reach import points
from robot_reach.robots import ur5e

result = reach.analyze(ur5e(), reach.ReachConfig(step=0.16, joint_cells=31),
                       positions=[points.point("drop_bin", (0.30, -0.45, 0.30))])
folder = result.save(Path(tempfile.mkdtemp()) / "ur5e")
for path in sorted(folder.rglob("*")):
    if path.is_file():
        print(f"{str(path.relative_to(folder)):28s} {path.stat().st_size / 1e3:8.1f} kB")

# %%
# What result.json says
# ---------------------
doc = json.loads((folder / "result.json").read_text())
print("schema:", doc["schema"], "->", reach.schema.parse(doc["schema"]))
print("sections:", sorted(doc))
print("arm factory:", doc["arm"]["factory"])  # how load() rebuilds the arm
print("grid:", doc["config"]["settings"]["grid_shape_text"], "· step (m):", doc["config"]["settings"]["step_xyz_m"])

# %%
# Load: the same arrays, a working arm
# ------------------------------------
again = reach.load(folder)
assert np.array_equal(again.reach.code, result.reach.code) and np.array_equal(again.reach.positions, result.reach.positions)
assert again.reach_config == result.reach_config
q, code = again.arm.inverse(again.reach.target(0, 0)[None])  # the rebuilt arm still solves IK
print("loaded:", again.arm.name, "· sets:", sorted(again.points), "· IK branches at one target:", q.shape[1])

# the joint maps come back from disk too: the same picture as before saving
from robot_reach.plots import figure

fig = figure(again, "joint ranges")

# %%
# Readable without robot_reach
# ----------------------------
# The reach map is an ordinary npz: numpy alone opens it.
with np.load(folder / "reach.reach.npz") as arrays:
    print({name: arrays[name].shape for name in list(arrays.files)[:6]}, "...")

# %%
# Old files still load
# --------------------
# A result saved by the PREVIOUS format (result.v3, frozen in the repo's test fixtures on 2026-12-06, with a kind of
# set the new contract no longer makes) loads with today's code, and its numbers match the ones recorded when it was
# saved.
try:
    fixtures = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "saved"
except NameError:  # run interactively: from a checkout's examples/ folder
    fixtures = Path("..").resolve() / "tests" / "fixtures" / "saved"
if (fixtures / "result_v3_sets").is_dir():
    expected = json.loads((fixtures / "expected.json").read_text())["result"]
    old = reach.load(fixtures / "result_v3_sets")
    print("saved as:", expected["schema"], "· now:", reach.schema.name("result", 4))
    print("bubble:", old.reach.n_positions, "positions x", old.reach.n_orientations, "orientations · sets:", sorted(old.points))
    assert old.reach.code_counts() == expected["bubble_code_counts"]
    assert old.summary()["reach"]["points_by_level"] == expected["summary_reach"]["points_by_level"]
    print("numbers match what was recorded at save time")
else:
    print("(the old-format fixtures ship with a checkout of the repo, not with the package)")

# %%
# The viewer, from the loaded result
# ----------------------------------
# What `reach.load(folder).display()` shows: the arm rebuilt from result.json, the map read from disk, the drop point.
from robot_reach.embed import embed

embed(again, "12_loaded", select=(0.30, -0.45, 0.30), walk=2)
