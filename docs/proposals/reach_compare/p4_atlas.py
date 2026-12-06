"""Proposal 4 prototype: the 2-D outline atlas + scorecard (static, matplotlib). No viewer.

    uv run --project /home/bam/robot_reach --extra viz --with scikit-image python docs/proposals/reach_compare/p4_atlas.py OUT_DIR

Writes, into OUT_DIR:
- outline-methods.png: one level, one section, three ways to draw its outline (convex hull, alpha shape, voxel contour)
  and how much area each claims; the 3-D convex-hull over-claim per robot and level goes into numbers.json.
- atlas.png: columns = the four levels (lock step), rows = top view (projection) and side section through the base;
  one outline per robot in its colour, all robots at their default base pose (the origin).
- scorecard.png: per level, each robot's volume (m^3) and its share of its own reachable volume.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull, Delaunay

from arms import COLORS, LEVEL_LABELS, LEVELS
from core import Fleet

NAMES = ["ur3e", "ur5e", "ur10e"]
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
SQUARE = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], float)


def grid3(fleet: Fleet, occ: np.ndarray) -> np.ndarray:
    _, shape = fleet.lattice_shape()
    return occ.reshape(shape)


def axes_of(fleet: Fleet):
    lo, shape = fleet.lattice_shape()
    return [lo[a] + np.arange(shape[a]) * fleet.step for a in range(3)]


def alpha_area(points2: np.ndarray, alpha_radius: float) -> tuple[float, list]:
    """2-D alpha shape by the Delaunay circumradius filter (Edelsbrunner): keep triangles whose circumradius is below
    `alpha_radius`. Returns (area, boundary edges)."""
    tri = Delaunay(points2)
    a, b, c = (points2[tri.simplices[:, k]] for k in range(3))
    la, lb, lc = (np.linalg.norm(b - c, axis=1), np.linalg.norm(a - c, axis=1), np.linalg.norm(a - b, axis=1))
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    radius = la * lb * lc / np.maximum(4 * area, 1e-12)
    keep = tri.simplices[radius < alpha_radius]
    edges = {}
    for t in keep:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            e = tuple(sorted((t[i], t[j])))
            edges[e] = edges.get(e, 0) + 1
    boundary = [points2[list(e)] for e, n in edges.items() if n == 1]
    return float(area[radius < alpha_radius].sum()), boundary


def outline_methods(fleet: Fleet, name: str, level: str, out: Path, numbers: dict):
    xs, ys, zs = axes_of(fleet)
    j0 = int(np.argmin(np.abs(ys)))
    occ = grid3(fleet, fleet.occupancy(level)[name])[:, j0, :]  # (nx, nz) section y = 0
    ii, kk = np.nonzero(occ)
    pts = np.column_stack([xs[ii], zs[kk]])
    step = fleet.step
    voxel_area = len(pts) * step * step
    hull = ConvexHull((pts[:, None] + SQUARE[None] * step / 2).reshape(-1, 2))  # around the pixels' corners
    hull_area = hull.volume  # 2-D "volume" is the area
    # the alpha shape over the pixels' corners too, so all three wrap the same squares
    a_area, a_edges = alpha_area(np.unique((pts[:, None] + SQUARE[None] * step / 2).reshape(-1, 2).round(9), axis=0), 1.5 * step)
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.8), sharex=True, sharey=True)
    titles = [f"convex hull: {hull_area:.2f} m²  (+{(hull_area / voxel_area - 1) * 100:.0f} %)",
              f"alpha shape (r = 1.5 voxel): {a_area:.2f} m²  ({(a_area / voxel_area - 1) * 100:+.0f} %)",
              f"voxel contour: {voxel_area:.2f} m²  (exact at this step)"]
    for ax, title in zip(axs, titles):
        ax.imshow(occ.T, origin="lower", extent=(xs[0] - step / 2, xs[-1] + step / 2, zs[0] - step / 2, zs[-1] + step / 2),
                  cmap=matplotlib.colors.ListedColormap(["white", "#c9d6e3"]), interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.plot([0], [0], "k+", ms=10)
        ax.set_xlabel("x (m)")
    c = COLORS[name]
    hv = np.append(hull.vertices, hull.vertices[0])
    axs[0].plot(hull.points[hv, 0], hull.points[hv, 1], color=c, lw=2.2)
    for e in a_edges:
        axs[1].plot(e[:, 0], e[:, 1], color=c, lw=2.2)
    axs[2].contour(xs, zs, occ.T.astype(float), levels=[0.5], colors=[c], linewidths=2.2)
    axs[0].set_ylabel("z (m)")
    fig.suptitle(f"{fleet.label(name)}, {LEVEL_LABELS[level]}: side section through the base (y = 0). "
                 "Shaded = voxels that pass. The hull spans the hole the arm cannot reach.", fontsize=11)
    for ax in axs:
        ax.set_xlim(xs[occ.any(axis=1)].min() - 0.2, xs[occ.any(axis=1)].max() + 0.2)
        ax.set_ylim(zs[occ.any(axis=0)].min() - 0.2, zs[occ.any(axis=0)].max() + 0.2)
    fig.tight_layout()
    fig.savefig(out / "outline-methods.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    numbers["outline_methods"] = {"robot": name, "level": level, "voxel_area_m2": voxel_area, "hull_area_m2": hull_area,
                                  "alpha_area_m2": a_area}
    # 3-D: convex hull volume vs voxel volume, per robot and level (the over-claim a hull outline would carry)
    hull3 = {}
    for n in fleet.names:
        g = fleet.grids[n]
        for lv in LEVELS:
            m = g.mask(lv)
            if m.sum() < 10:
                continue
            vox = float(m.sum()) * g.step ** 3
            # WHY the voxels' corners, not their centres: a voxel counts as a full cube, so the hull must wrap cubes too
            corners = (g.positions[m][:, None] + CORNERS[None] * g.step / 2).reshape(-1, 3)
            hv = ConvexHull(corners).volume
            hull3[f"{n}/{lv}"] = {"voxel_m3": round(vox, 4), "hull_m3": round(hv, 4), "overclaim_pct": round((hv / vox - 1) * 100, 1)}
    numbers["hull_overclaim_3d"] = hull3


def atlas(fleet: Fleet, out: Path, numbers: dict):
    xs, ys, zs = axes_of(fleet)
    j0 = int(np.argmin(np.abs(ys)))
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.6), sharex="row", sharey="row")
    for col, level in enumerate(LEVELS):
        occ = fleet.occupancy(level)
        for name in fleet.names[::-1]:  # biggest first, so the small one's fill sits on top
            g = grid3(fleet, occ[name]).astype(float)
            top = g.max(axis=2)  # projection along z: anywhere in the column
            side = g[:, j0, :]
            c = COLORS[name]
            for row, (img, ya) in enumerate(((top, ys), (side, zs))):
                ax = axs[row, col]
                if img.any():
                    ax.contourf(xs, ya, img.T, levels=[0.5, 1.5], colors=[c], alpha=0.12)
                    ax.contour(xs, ya, img.T, levels=[0.5], colors=[c], linewidths=2.0)
        for row in range(2):
            ax = axs[row, col]
            ax.set_aspect("equal")
            ax.plot([0], [0], "k+", ms=10)
            ax.grid(alpha=0.25)
        axs[0, col].set_title(LEVEL_LABELS[level], fontsize=13)
        axs[1, col].set_xlabel("x (m)")
    axs[0, 0].set_ylabel("TOP view (projection)\ny (m)", fontsize=11)
    axs[1, 0].set_ylabel("SIDE section, y = 0\nz (m)", fontsize=11)
    handles = [plt.Line2D([], [], color=COLORS[n], lw=3, label=fleet.label(n)) for n in fleet.names]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=12, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "atlas.png", dpi=100)
    plt.close(fig)


def scorecard(fleet: Fleet, out: Path, numbers: dict):
    vol = {lv: fleet.volume_m3(lv) for lv in LEVELS}
    numbers["volume_m3"] = {lv: {n: round(v, 4) for n, v in d.items()} for lv, d in vol.items()}
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    width = 0.8 / len(fleet.names)
    x = np.arange(len(LEVELS))
    for k, n in enumerate(fleet.names):
        v = np.array([vol[lv][n] for lv in LEVELS])
        share = v / max(v[0], 1e-12) * 100
        bars = axs[0].bar(x + (k - (len(fleet.names) - 1) / 2) * width, v, width * 0.92, color=COLORS[n], label=fleet.label(n))
        axs[0].bar_label(bars, labels=[f"{a:.2f}" for a in v], fontsize=8, padding=2)
        bars = axs[1].bar(x + (k - (len(fleet.names) - 1) / 2) * width, share, width * 0.92, color=COLORS[n])
        axs[1].bar_label(bars, labels=[f"{a:.0f}%" for a in share], fontsize=8, padding=2)
    for ax in axs:
        ax.set_xticks(x, [LEVEL_LABELS[lv] for lv in LEVELS])
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("volume (m³)")
    axs[0].set_title("How much space, per level (same 75 mm voxel, same 132 orientations)", fontsize=10)
    axs[1].set_ylabel("% of the robot's own reachable volume")
    axs[1].set_title("How much of it is good (scale-free: compares a small arm with a big one)", fontsize=10)
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "scorecard.png", dpi=110)
    plt.close(fig)


def main(out_dir: str, names=NAMES) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fleet = Fleet.load(names)
    numbers = {"phase_error_m": fleet.phase_error(), "step_m": fleet.step}
    outline_methods(fleet, "ur5e", "hemisphere", out, numbers)
    atlas(fleet, out, numbers)
    scorecard(fleet, out, numbers)
    (out / "p4-numbers.json").write_text(json.dumps(numbers, indent=1))
    print(json.dumps(numbers, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:] or NAMES))
