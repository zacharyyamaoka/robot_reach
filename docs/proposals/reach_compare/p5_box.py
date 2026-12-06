"""Proposal 5 prototype: compare inside a work box, as the placement view does. Rows = robots, columns = the four levels
(lock step), cell = % of the box's sample points covered. Two placements per robot: its normal location (base at the
origin, the box in front of it) and its own best placement (`placement.optimise`, x / y / z free, per level), so a
small arm is judged where it would actually be mounted.

    uv run --project /home/bam/robot_reach --extra viz python docs/proposals/reach_compare/p5_box.py OUT_DIR

Writes box-table.png (the two heat-map tables), box-outlines.png (top view of the box at mid-height, each robot's
outline clipped to the box, per level) and p5-numbers.json.

Limit, stated: grids are built without the arm body, so placement's belt-plane check is OFF here (`floor_checked`
False): a best placement may put the arm's body through the box floor. The real view turns it on (it has the arm).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from arms import COLORS, LEVEL_LABELS, LEVELS
from core import Fleet
from robot_reach.placement import Param, WorkBox, covered_mask, optimise, place

NAMES = ["ur3e", "ur5e", "ur10e"]
BOX = WorkBox(size=(0.6, 0.4, 0.2), center=(0.45, 0.0, 0.10))  # a belt section in front of the base, 0.15-0.75 m out
STEP = 0.025  # box sample spacing, m (finer than the 75 mm reach voxel: it samples the box, not the arm)


def main(out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fleet = Fleet.load(NAMES)
    numbers = {"box": {"size_m": BOX.size, "center_m": BOX.center}, "default": {}, "best": {}}
    default = np.zeros((len(NAMES), len(LEVELS)))
    best = np.zeros_like(default)
    poses = {}
    t0 = time.perf_counter()
    for i, n in enumerate(NAMES):
        g = fleet.grids[n]
        r = g.reach_radius
        params = {"x": Param.free(BOX.center[0] - 0.3 - r, BOX.center[0] + 0.3 + r), "y": Param.free(-0.2 - r, 0.2 + r),
                  "z": Param.free(BOX.floor_z, BOX.center[2] + 0.1 + r)}
        for j, lv in enumerate(LEVELS):
            p = place(g, BOX, np.zeros(6), kind=lv, step=STEP, clear_floor=False)
            default[i, j] = p.coverage * 100
            s = optimise(g, BOX, params=params, kind=lv, step=STEP, clear_floor=False, coarse=2048, rounds=8)
            best[i, j] = s.best.coverage * 100
            poses[(n, lv)] = s.best.pose
            numbers["default"].setdefault(n, {})[lv] = round(default[i, j], 1)
            numbers["best"].setdefault(n, {})[lv] = {"coverage_pct": round(best[i, j], 1),
                                                    "base_xyz_m": [round(float(v), 3) for v in s.best.pose[:3]]}
    numbers["seconds"] = round(time.perf_counter() - t0, 1)

    fig, axs = plt.subplots(1, 2, figsize=(13, 3.4))
    for ax, data, title in ((axs[0], default, "Normal location: base at the origin, box 0.15–0.75 m in front"),
                            (axs[1], best, "Each robot at its own best placement (x, y, z free, per level)")):
        ax.imshow(data, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(len(NAMES)):
            for j in range(len(LEVELS)):
                ax.text(j, i, f"{data[i, j]:.0f} %", ha="center", va="center", fontsize=12,
                        color="white" if data[i, j] > 60 else "black")
        ax.set_xticks(range(len(LEVELS)), [LEVEL_LABELS[lv] for lv in LEVELS])
        ax.set_yticks(range(len(NAMES)), [fleet.label(n) for n in NAMES])
        ax.set_title(title, fontsize=10)
    fig.suptitle("% of a 0.6 × 0.4 × 0.2 m box covered (25 mm box samples, 75 mm reach voxels, world-down approach)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "box-table.png", dpi=110)
    plt.close(fig)

    # top view of the box at mid-height: each robot's covered area, as an outline, per level (normal location)
    local = BOX.local_points(STEP)
    mid = np.isclose(local[:, 2], local[np.argmin(np.abs(local[:, 2])), 2])
    pts = BOX.to_world(local[mid])
    xs, ys = np.unique(pts[:, 0].round(6)), np.unique(pts[:, 1].round(6))
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.6), sharey=True)
    for j, lv in enumerate(LEVELS):
        ax = axs[j]
        ax.add_patch(plt.Rectangle((BOX.center[0] - BOX.size[0] / 2, BOX.center[1] - BOX.size[1] / 2), BOX.size[0], BOX.size[1],
                                   fill=False, ec="#555", lw=1.2, ls="--"))
        for n in NAMES[::-1]:
            cov = covered_mask(fleet.grids[n], pts, np.zeros(6), lv)
            img = np.zeros((len(xs), len(ys)))
            img[np.searchsorted(xs, pts[:, 0].round(6)), np.searchsorted(ys, pts[:, 1].round(6))] = cov
            img = np.pad(img, 1)
            ex = np.concatenate([[xs[0] - STEP], xs, [xs[-1] + STEP]])
            ey = np.concatenate([[ys[0] - STEP], ys, [ys[-1] + STEP]])
            if img.any():
                ax.contourf(ex, ey, img.T, levels=[0.5, 1.5], colors=[COLORS[n]], alpha=0.15)
                ax.contour(ex, ey, img.T, levels=[0.5], colors=[COLORS[n]], linewidths=2.2)
        ax.set_title(f"{LEVEL_LABELS[lv]}: " + " · ".join(f"{fleet.label(n)} {numbers['default'][n][lv]:.0f}%" for n in NAMES), fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlim(BOX.center[0] - BOX.size[0] / 2 - 0.05, BOX.center[0] + BOX.size[0] / 2 + 0.05)
        ax.set_ylim(BOX.center[1] - BOX.size[1] / 2 - 0.05, BOX.center[1] + BOX.size[1] / 2 + 0.05)
        ax.set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    handles = [plt.Line2D([], [], color=COLORS[n], lw=3, label=fleet.label(n)) for n in NAMES]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "box-outlines.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    (out / "p5-numbers.json").write_text(json.dumps(numbers, indent=1))
    print(json.dumps(numbers, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
