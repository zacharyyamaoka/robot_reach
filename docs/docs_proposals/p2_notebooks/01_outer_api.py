# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 01 · The whole library in three calls
#
# **analyze → save → load → display.** Everything else in these docs is what happens inside one of these calls, or
# what you do with its result. The arm is a UR5e (closed-form IK, 8 branches); its workspace is computed once,
# written to plain files, read back with the arm rebuilt, and shown in the viewer.

# %%
import robot_reach as rr
from robot_reach.robots import ur5e

result = rr.analyze(ur5e(), steps_across=12, joint_cells=61)  # the gallery's coarse grid: seconds, not minutes
result.summary()["reach"]

# %% [markdown]
# `save` writes `result.json` + three `.npz` files: no pickle, readable without this library.

# %%
folder = result.save("out/docs_ur5e")
sorted(p.name for p in folder.iterdir())

# %% [markdown]
# `load` rebuilds the arm from the factory recorded in `result.json`, so the loaded result can still solve IK.

# %%
again = rr.load(folder)
again.arm.name, again.reach.code.shape

# %% [markdown]
# `again.display()` opens the live viewer and blocks. In a notebook, show the same viewer's 3-D scene inline instead:
# viser's own `get_scene_serializer().show()` (stock since viser 1.0) — orbit and zoom it; the panels and anything
# that runs Python (click a voxel → solve) need the live viewer.

# %%
from robot_reach.viewer import ReachViewer

viewer = ReachViewer(again, port=0)
viewer.server.get_scene_serializer().show(height=460)
viewer.stop()
