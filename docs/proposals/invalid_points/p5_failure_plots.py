"""Proposal 5 prototype: failure plots. 2-D pictures of WHERE and WHY, from the saved map alone (matplotlib), and the
same pictures in the real viewer's side panel.

    uv run --project /home/bam/robot_reach --extra viz --with scipy python docs/proposals/invalid_points/p5_failure_plots.py figures OUT_DIR
    uv run --project /home/bam/robot_reach --extra viz --with scipy python docs/proposals/invalid_points/p5_failure_plots.py view ur5e_cell

Figures (one per arm where it applies):
- atlas: horizontal layers (planar arms: their plane), each cell coloured by the reason nothing works there (closest
  to working), working cells pale green, enclosed holes ringed magenta.
- profile: the share of IK answers ending on each code against distance from the base axis and against height.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from robot_reach.codes import Code

from arms import LABELS
from base import FAILURE_COLORS, ProtoViewer, dominant_failure, label, load, serve
from holes import find_holes

OK_RGB = (196, 230, 200)
HOLE_EDGE = "#cc0099"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def cell_rgb(m) -> np.ndarray:
    works = m.valid_mask.any(axis=1)
    rgb = np.zeros((m.n_positions, 3), np.uint8)
    reason = dominant_failure(m.code)
    for c, col in FAILURE_COLORS.items():
        rgb[reason == int(c)] = col
    rgb[works] = OK_RGB
    return rgb


def legend_handles(codes):
    from matplotlib.patches import Patch

    out = [Patch(facecolor=np.array(OK_RGB) / 255, label="works (some orientation)")]
    out += [Patch(facecolor=np.array(FAILURE_COLORS[Code(int(c))]) / 255, label=label(c)) for c in codes if Code(int(c)) in FAILURE_COLORS]
    out += [Patch(facecolor="none", edgecolor=HOLE_EDGE, lw=1.5, label="enclosed hole (per layer)")]
    return out


def atlas(result, max_layers: int = 8):
    """Small multiples of layers along the arm's layer axis; planar arms: the one plane."""
    plt = _plt()
    m, step = result.reach, float(result.config["step"])
    p = m.positions
    holes = find_holes(p, step, m.workspace("reachable"))
    axis = holes.layer_axis
    other = [a for a in range(3) if a != axis]
    rgb = cell_rgb(m)
    layer_vals = np.unique(np.round(p[:, axis], 6))
    if len(layer_vals) > max_layers:  # keep evenly spaced layers, always the middle of the reach
        layer_vals = layer_vals[np.linspace(0, len(layer_vals) - 1, max_layers).round().astype(int)]
    n = len(layer_vals)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols + 1.8, 2.5 * rows + 0.4), dpi=120, squeeze=False)
    lo = p[:, other].min(0) - step / 2
    hi = p[:, other].max(0) + step / 2
    for ax, v in zip(axes.flat, layer_vals):
        sel = np.abs(p[:, axis] - v) < step / 4
        ij = np.round((p[sel][:, other] - p[:, other].min(0)) / step).astype(int)
        shape = np.round((p[:, other].max(0) - p[:, other].min(0)) / step).astype(int) + 1
        img = np.full((shape[1], shape[0], 3), 255, np.uint8)
        img[ij[:, 1], ij[:, 0]] = rgb[sel]
        ax.imshow(img, origin="lower", interpolation="nearest", extent=[lo[0], hi[0], lo[1], hi[1]])
        hp = p[sel & holes.slice_hole]
        for x, y in hp[:, other]:
            ax.add_patch(plt.Rectangle((x - step / 2, y - step / 2), step, step, fill=False, ec=HOLE_EDGE, lw=1.4))
        ax.set_title(f"{'xyz'[axis]} = {v:+.2f} m", loc="left")
        ax.set_aspect("equal")
        ax.set_xlabel(f"{'xyz'[other[0]]} (m)")
        ax.set_ylabel(f"{'xyz'[other[1]]} (m)")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    present = sorted(set(int(c) for c in dominant_failure(m.code)[~m.valid_mask.any(axis=1)]), key=lambda c: list(FAILURE_COLORS).index(Code(c)))
    fig.legend(handles=legend_handles(present), loc="center right", frameon=False, fontsize=7)
    fig.suptitle(f"{LABELS.get(m.arm_name, m.arm_name)}: why nothing works where nothing works (closest-to-working reason)", x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.8 if cols > 1 else 0.62, 0.96))
    return fig, {"layers": int(n), "slice_holes": holes.n_slice_holes, "slice_hole_points": int(holes.slice_hole.sum())}


def profile(result, bins: int = 12):
    """Share of IK answers by final code vs distance from the base axis and vs height (PAD and duplicate slots out)."""
    plt = _plt()
    m = result.reach
    p = m.positions
    planar = np.ptp(p[:, 1]) == 0
    radius = np.abs(p[:, 0]) if planar else np.hypot(p[:, 0], p[:, 1])
    codes = [c for c in (Code.OK, *FAILURE_COLORS) if c != Code.EXCLUDED]
    counts = np.stack([np.sum(m.code.reshape(m.n_positions, -1) == c, axis=1) for c in codes], 1).astype(float)  # (P, C)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.0), dpi=120)
    stats = {}
    for ax, v, name in ((axes[0], radius, "horizontal distance from the base axis (m)" if not planar else "|x| (m)"), (axes[1], p[:, 2], "height z (m)")):
        edges = np.linspace(v.min(), v.max() + 1e-9, bins + 1)
        k = np.clip(np.digitize(v, edges) - 1, 0, bins - 1)
        tot = np.stack([counts[k == b].sum(0) for b in range(bins)])
        share = tot / np.maximum(tot.sum(1, keepdims=True), 1)
        mid = (edges[:-1] + edges[1:]) / 2
        bottom = np.zeros(bins)
        for ci, c in enumerate(codes):
            if share[:, ci].max() < 1e-4:
                continue
            col = np.array((46, 160, 67) if c == Code.OK else FAILURE_COLORS[c]) / 255
            ax.bar(mid, share[:, ci], width=(edges[1] - edges[0]) * 0.92, bottom=bottom, color=col, label=label(c))
            bottom += share[:, ci]
        ax.set_xlabel(name)
        ax.set_ylabel("share of IK answers")
        ax.set_ylim(0, 1)
        stats[name] = {label(c): round(float(share[:, ci].mean()), 3) for ci, c in enumerate(codes) if share[:, ci].max() >= 1e-4}
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="center right", frameon=False, fontsize=7)
    fig.suptitle(f"{LABELS.get(m.arm_name, m.arm_name)}: what every IK answer ended as, by position", x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.8, 0.94))
    return fig, stats


def figures(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    numbers = {}
    for name in ("ur5e_cell", "shoulder3", "five_bar"):
        result = load(name)
        fig, a = atlas(result, max_layers=8 if name == "ur5e_cell" else 4)
        fig.savefig(out / f"p5-atlas-{name}.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        fig, s = profile(result)
        fig.savefig(out / f"p5-profile-{name}.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        numbers[name] = {"atlas": a, "profile": s}
        print(name, a, flush=True)
    (out / "p5-numbers.json").write_text(json.dumps(numbers, indent=2))
    return 0


class PlotsViewer(ProtoViewer):
    """The same figures inside the stock side panel, as the Joint space "Picture" does today."""

    FOLDER = "Failure plots"

    def build_extra(self, g):
        from robot_reach.plots import figure_rgb

        self.pics = {"layers: why nothing works": figure_rgb(atlas(self.result, 8 if self.reach.task == "pose" else 4)[0]),
                     "answers by position": figure_rgb(profile(self.result)[0])}
        self.p_pick = g.add_dropdown("Plot", tuple(self.pics), initial_value=tuple(self.pics)[0])
        self.p_img = g.add_image(self.pics[self.p_pick.value], format="png")
        self.p_pick.on_update(lambda _e: setattr(self.p_img, "image", self.pics[self.p_pick.value]))


def main():
    if sys.argv[1] == "figures":
        return figures(Path(sys.argv[2]))
    name = sys.argv[2] if len(sys.argv) > 2 else "ur5e_cell"
    serve(PlotsViewer(load(name)))


if __name__ == "__main__":
    sys.exit(main())
