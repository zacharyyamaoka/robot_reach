"""
14 · Bring your own arm: an `Arm` from your fk and ik
=====================================================

Everything so far ran on arms that ship with robot_reach. Yours is two batched numpy functions:

* `fk(q)`: `(N, dof)` joint angles -> `(N, 4, 4)` tool poses (or `(poses, ok)` / `(poses, code)` when FK can fail);
* `ik(T)`: `(N, 4, 4)` targets -> every IK solution, `q (N, S, dof)`, and a `Code` per solution `(N, S)`.

Here: a SCARA (two horizontal revolute joints and a vertical prismatic one), written from scratch in a few lines.
Its IK has two branches (elbow left / right). robot_reach re-checks every answer it returns, so a sloppy IK cannot
overclaim.
"""

# %%
# The arm: two functions and its limits
# -------------------------------------
import numpy as np

import robot_reach as reach

A1, A2, TOP = 0.35, 0.30, 0.40  # link lengths and the height of the quill's top (m)


def fk(q):
    """(N, 3) [shoulder rad, elbow rad, quill m] -> (N, 4, 4): the tool points straight down."""
    x = A1 * np.cos(q[:, 0]) + A2 * np.cos(q[:, 0] + q[:, 1])
    y = A1 * np.sin(q[:, 0]) + A2 * np.sin(q[:, 0] + q[:, 1])
    T = np.tile(np.diag([1.0, -1.0, -1.0, 1.0]), (len(q), 1, 1))
    T[:, 0, 3], T[:, 1, 3], T[:, 2, 3] = x, y, TOP - q[:, 2]
    return T


def ik(T):
    """(N, 4, 4) -> q (N, 2, 3), code (N, 2): elbow left and right. Position only (task="position")."""
    x, y, z = T[:, 0, 3], T[:, 1, 3], T[:, 2, 3]
    c2 = (x**2 + y**2 - A1**2 - A2**2) / (2 * A1 * A2)
    reachable = np.abs(c2) <= 1.0
    q = np.zeros((len(T), 2, 3))
    for branch, sign in enumerate((+1.0, -1.0)):
        q2 = sign * np.arccos(np.clip(c2, -1.0, 1.0))
        q[:, branch, 0] = np.arctan2(y, x) - np.arctan2(A2 * np.sin(q2), A1 + A2 * np.cos(q2))
        q[:, branch, 1] = q2
        q[:, branch, 2] = TOP - z
    code = np.where(reachable[:, None], reach.Code.OK, reach.Code.NO_SOLUTION).astype(np.int8).repeat(2, axis=1)
    return q, code


def skeleton(q):
    """Points to draw: base, elbow, wrist, tool tip."""
    elbow = np.stack([A1 * np.cos(q[:, 0]), A1 * np.sin(q[:, 0]), np.full(len(q), TOP)], -1)
    tip = fk(q)[:, :3, 3]
    wrist = tip.copy()
    wrist[:, 2] = TOP
    base = np.zeros_like(tip)
    base[:, 2] = TOP
    return np.stack([np.zeros_like(tip), base, elbow, wrist, tip], axis=1)


arm = reach.Arm(
    name="my_scara",
    joint_names=("shoulder", "elbow", "quill"),
    lower=(np.deg2rad(-130), np.deg2rad(-145), 0.0),
    upper=(np.deg2rad(130), np.deg2rad(145), 0.30),
    fk=fk,
    ik=ik,
    task="position",
    skeleton=skeleton,
    description="SCARA: two revolute joints in the horizontal plane + a 0.30 m quill",
)

# %%
# Check it before you trust it
# ----------------------------
# The round trip and the limits, by hand: FK of every IK answer lands on its target; one branch breaks a joint limit.
T = fk(np.array([[0.4, 1.2, 0.10]]))
q, code = arm.inverse(T)
print("IK branches:", np.rad2deg(q[0, :, :2]).round(1).tolist(), "quill", q[0, :, 2].round(3).tolist())
print("re-checked:", [reach.Code(c).name for c in arm.check(q[0])])
assert np.allclose(fk(q[0])[:, :3, 3], T[0, :3, 3])

# %%
# Analyse it like any other arm
# -----------------------------
result = reach.analyze(arm, reach.ReachConfig(steps_across=14))
summary = result.summary()["reach"]
print(f"{summary['positions']} positions; branches by code: {summary['branch_codes']}")
n_answers = result.reach.n_solutions.max(axis=1)  # (P,) working IK answers per grid point
reachable = n_answers > 0
print(f"reachable: {reachable.sum()} of {len(n_answers)} grid points; of those, two answers at "
      f"{np.mean(n_answers[reachable] == 2):.0%}, one at {np.mean(n_answers[reachable] == 1):.0%}")

# %%
# Its joint ranges
# ----------------
# Which part of each joint's range the working IK answers actually use (the grey band is the limit).
from robot_reach.plots import figure

fig = figure(result, "joint ranges")

# %%
# The viewer
# ----------
# Coloured by IK solutions (two inside, one where an elbow branch hits its limit); a point is clicked and both
# answers stepped. To keep it: `result.save("out/my_scara")`; `reach.load` rebuilds an arm only from an importable
# factory (`meta["factory"]`), so a script-local arm like this one loads as data.
from robot_reach.embed import embed

embed(result, "14_my_scara", select=(0.30, 0.35, 0.20), walk=2, color_by="IK solutions")
