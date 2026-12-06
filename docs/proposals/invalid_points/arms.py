"""The arms the invalid-points proposals (2026-12-06) are measured on, and their "policy".

"Policy" = everything that turns a raw IK answer into a rejection after the solver returned it: the library's
re-checks (joint limits with the +-2pi twin, the FK round trip, duplicates, torque, singular) and the arm's own
admit rules (collision codes from FK/IK or the `Arm.collision` adapter, `analyze(floor_z=)`).

- `ur5e_cell`: robot_reach's closed-form UR5e in a toy cell. Its stock limits (+-360 deg, elbow +-180) never
  bind, so the cell tightens them (a cable-dressed install: shoulder_lift kept above horizontal, elbow +-150 deg),
  puts the base on a table (`floor_z=0`), and adds a toy collision adapter: an overhead camera box
  (ENVIRONMENT_COLLISION) and a keep-out column around the base for the wrist (SELF_COLLISION).
- `five_bar`, `shoulder3`: the stock examples, as `examples.EXAMPLES` runs them (shoulder3 on a floor at z = 0).

The adapter also returns its signed clearance (`ToyCell.clearance`) so the policy trace can say "by how much".
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from robot_reach.codes import Code
from robot_reach.robots import five_bar, shoulder3, ur5e

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "out" / "invalid_points"  # out/ is gitignored: results are recomputed, never committed
MEDIA = OUT / "media"

D = np.deg2rad


@dataclasses.dataclass(frozen=True)
class ToyCell:
    """A camera box over the table and a keep-out column around the base, checked on the skeleton.

    WHY the skeleton, densified: robot_reach has no collision model (codes.py); a toy adapter on skeleton points
    is enough to make real ENVIRONMENT/SELF_COLLISION codes the viewer has to explain."""

    camera_center: tuple[float, float, float] = (0.35, 0.30, 0.55)
    camera_half: tuple[float, float, float] = (0.10, 0.10, 0.08)
    column_radius: float = 0.11  # m around the base's z axis
    column_top: float = 0.30  # m: the wrist may pass over the base above this height
    wrist_from: int = 5  # skeleton index of the first wrist point (UR skeleton: base, J1, offsets, J2, J3, J4, J5, tool)

    def points(self, arm, q):
        chain = arm.chain(q)  # (N, K, 3)
        a, b = chain[:, :-1], chain[:, 1:]
        t = np.linspace(0, 1, 5)[None, None, :, None]
        dense = (a[:, :, None] + t * (b - a)[:, :, None]).reshape(len(q), -1, 3)
        seg = np.repeat(np.arange(chain.shape[1] - 1), 5)
        return dense, seg

    def clearance(self, arm, q) -> tuple[np.ndarray, np.ndarray]:
        """(camera clearance (N,) m, column clearance (N,) m): signed, negative = inside."""
        pts, seg = self.points(arm, q)
        c, h = np.asarray(self.camera_center), np.asarray(self.camera_half)
        d = np.abs(pts - c) - h
        outside = np.linalg.norm(np.maximum(d, 0), axis=-1)
        inside = np.minimum(d.max(-1), 0)
        cam = (outside + inside)[:, seg >= 1].min(1)  # links only (the base point sits still)
        wrist = pts[:, seg >= self.wrist_from]
        r = np.hypot(wrist[..., 0], wrist[..., 1])
        col = np.where(wrist[..., 2] < self.column_top, r - self.column_radius, np.inf).min(1)
        return cam, col

    def __call__(self, arm, q) -> np.ndarray:
        cam, col = self.clearance(arm, q)
        code = np.full(len(q), int(Code.OK), np.int8)
        code[col < 0] = Code.SELF_COLLISION
        code[(cam < 0) & (code == Code.OK)] = Code.ENVIRONMENT_COLLISION
        return code


CELL = ToyCell()
UR_LIMITS_DEG = {  # the cell's tightened limits (stock: +-360, elbow +-180)
    "shoulder_pan": (-170.0, 170.0),
    "shoulder_lift": (-180.0, 0.0),
    "elbow": (-150.0, 150.0),
    "wrist_1": (-360.0, 360.0),
    "wrist_2": (-360.0, 360.0),
    "wrist_3": (-360.0, 360.0),
}


def ur5e_cell():
    arm = ur5e()
    lo = tuple(D(UR_LIMITS_DEG[n][0]) for n in arm.joint_names)
    hi = tuple(D(UR_LIMITS_DEG[n][1]) for n in arm.joint_names)
    holder = {}
    # WHY a file-path factory: `rr.load()` rebuilds the arm from meta["factory"]; the stock ur5e entry would
    # rebuild an arm WITHOUT this cell's limits and adapter, and the viewer would re-check postures wrongly.
    meta = {**arm.meta, "factory": [str(Path(__file__).resolve()), "ur5e_cell", {}]}
    arm = dataclasses.replace(arm, name="ur5e_cell", lower=lo, upper=hi, collision=lambda q: CELL(holder["arm"], q), meta=meta,
                              description="UR5e in a toy cell: tightened limits, table at z=0, camera box, base keep-out")
    holder["arm"] = arm
    return arm


# name -> (factory, analyze kwargs). WHY step 0.1 m for the UR5e: 132 orientations x 8 IK solutions per point;
# 0.1 m keeps one analyze() near a minute on 6 cores and the trace under a few MB.
ARMS = {
    "ur5e_cell": (ur5e_cell, {"step": 0.10, "floor_z": 0.0, "joint_axes": [(1, 2)], "joint_cells": 31}),
    "shoulder3": (shoulder3, {"floor_z": 0.0}),
    "five_bar": (five_bar, {}),
}
LABELS = {"ur5e_cell": "UR5e in a toy cell", "shoulder3": "3-DOF shoulder (floor z=0)", "five_bar": "2-DOF five-bar"}
