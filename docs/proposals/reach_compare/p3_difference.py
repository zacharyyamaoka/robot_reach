"""Proposal 3 prototype: difference voxels. Two robots (A, B) on one world lattice, one level (lock step), each lattice
point one of: A only / B only / both. With 3+ robots: "how many robots reach it" (0..N), or each point coloured by the
SMALLEST set that reaches it.

    # static figure + numbers
    uv run --project /home/bam/robot_reach --extra viz --with scipy python docs/proposals/reach_compare/p3_difference.py figure OUT_DIR
    # the viewer (gizmo on every base; A / B / Workspace drop-downs)
    uv run --project /home/bam/robot_reach --extra viz python docs/proposals/reach_compare/p3_difference.py view ur3e ur5e ur10e

WHY "both" is pale grey and the two "only" sets are saturated: the answer is the difference; agreement is context
(the house rule: only what differs gets colour).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from arms import COLORS, LEVEL_LABELS, LEVELS, rgb
from core import Fleet

BOTH = (200, 200, 205)
PAIRS = (("ur3e", "ur5e"), ("ur5e", "ur10e"))


def classify(occ_a: np.ndarray, occ_b: np.ndarray) -> np.ndarray:
    """(N,) int8: 0 neither, 1 A only, 2 B only, 3 both."""
    return (occ_a.astype(np.int8) + 2 * occ_b.astype(np.int8))


def counts(fleet: Fleet, a: str, b: str) -> dict:
    out = {}
    v = fleet.step ** 3
    for lv in LEVELS:
        occ = fleet.occupancy(lv)
        c = classify(occ[a], occ[b])
        out[lv] = {"a_only_m3": round(float((c == 1).sum()) * v, 3), "b_only_m3": round(float((c == 2).sum()) * v, 3),
                   "both_m3": round(float((c == 3).sum()) * v, 3)}
    return out


# ============================================================================== static figure
def figure(out: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fleet = Fleet.load(["ur3e", "ur5e", "ur10e"])
    lo, shape = fleet.lattice_shape()
    xs = lo[0] + np.arange(shape[0]) * fleet.step
    zs = lo[2] + np.arange(shape[2]) * fleet.step
    j0 = int(np.argmin(np.abs(lo[1] + np.arange(shape[1]) * fleet.step)))
    numbers = {}
    fig, axs = plt.subplots(len(PAIRS), 4, figsize=(17, 8.2), sharex=True, sharey=True)
    for row, (a, b) in enumerate(PAIRS):
        numbers[f"{a}_vs_{b}"] = counts(fleet, a, b)
        for col, lv in enumerate(LEVELS):
            occ = fleet.occupancy(lv)
            c = classify(occ[a], occ[b]).reshape(shape)[:, j0, :]
            cmap = ListedColormap(["white", COLORS[a], COLORS[b], "#c8c8cd"])
            ax = axs[row, col]
            ax.imshow(c.T, origin="lower", cmap=cmap, vmin=0, vmax=3, interpolation="nearest",
                      extent=(xs[0] - fleet.step / 2, xs[-1] + fleet.step / 2, zs[0] - fleet.step / 2, zs[-1] + fleet.step / 2))
            ax.plot([0], [0], "k+", ms=10)
            n = numbers[f"{a}_vs_{b}"][lv]
            ax.set_title(f"{LEVEL_LABELS[lv]}\n{fleet.label(a)} only {n['a_only_m3']:.2f} · {fleet.label(b)} only {n['b_only_m3']:.2f}"
                         f" · both {n['both_m3']:.2f} m³", fontsize=9)
            ax.set_aspect("equal")
        axs[row, 0].set_ylabel(f"{fleet.label(a)} vs {fleet.label(b)}\nz (m), section y = 0")
    for ax in axs[-1]:
        ax.set_xlabel("x (m)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[n]) for n in ("ur3e", "ur5e", "ur10e")] + [plt.Rectangle((0, 0), 1, 1, color="#c8c8cd")]
    fig.legend(handles, ["UR3e only", "UR5e only", "UR10e only", "both"], loc="upper center", ncol=4, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "difference.png", dpi=100)
    plt.close(fig)

    # 3+ robots: the smallest set that reaches each point, top view of hemisphere (z-projection would hide layers, so
    # one horizontal section through the shoulders' height)
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
    zs_all = lo[2] + np.arange(shape[2]) * fleet.step
    k0 = int(np.argmin(np.abs(zs_all - 0.15)))
    ys = lo[1] + np.arange(shape[1]) * fleet.step
    for col, lv in enumerate(LEVELS):
        occ = fleet.occupancy(lv)
        count = sum(occ[n].astype(int) for n in fleet.names).reshape(shape)[:, :, k0]
        ax = axs[col]
        im = ax.imshow(count.T, origin="lower", cmap=ListedColormap(["white", "#fde0c5", "#f59e4c", "#a23b03"]), vmin=0, vmax=3,
                       interpolation="nearest", extent=(xs[0] - fleet.step / 2, xs[-1] + fleet.step / 2, ys[0] - fleet.step / 2, ys[-1] + fleet.step / 2))
        ax.set_title(LEVEL_LABELS[lv])
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        numbers.setdefault("count_section_z015", {})[lv] = {str(k): int((count == k).sum()) for k in range(4)}
    axs[0].set_ylabel(f"y (m), section z = {zs_all[k0]:.2f} m")
    fig.colorbar(im, ax=axs, ticks=[0, 1, 2, 3], label="robots that reach it", shrink=0.8)
    fig.savefig(out / "difference-count.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return numbers


# ============================================================================== the viewer
def view(names, port: int, poses) -> int:
    import viser
    import viser.transforms as tf

    from robot_reach.placement import pose_matrix

    fleet = Fleet.load(names)
    fleet.pose.update(poses)
    s = viser.ViserServer(host="127.0.0.1", port=port)
    s.gui.configure_theme(control_layout="fixed", control_width="medium")
    g_level = s.gui.add_dropdown("Workspace", LEVELS, initial_value="hemisphere")
    g_a = s.gui.add_dropdown("A", tuple(names), initial_value=names[0])
    g_b = s.gui.add_dropdown("B", tuple(names) + ("(all: count)",), initial_value=names[1])
    g_cut = s.gui.add_checkbox("Cutaway (hide y > 0)", True)
    g_both = s.gui.add_checkbox("Show 'both'", True)
    table = s.gui.add_markdown("")
    lock = threading.Lock()
    controls = {}

    def redraw():
        with lock:
            pts = fleet.lattice
            occ = fleet.occupancy(g_level.value, pts)
            keep_y = pts[:, 1] <= 1e-9 if g_cut.value else np.ones(len(pts), bool)
            v = fleet.step ** 3
            if g_b.value == "(all: count)":
                count = sum(occ[n].astype(int) for n in names)
                ramp = np.array([(0, 0, 0), (253, 224, 197), (245, 158, 76), (162, 59, 3), (90, 30, 0)], np.uint8)
                sel = (count > 0) & keep_y
                colors = ramp[np.minimum(count[sel], 4)]
                rows = "\n".join(f"| reached by {k} | {(count == k).sum() * v:.2f} |" for k in range(1, len(names) + 1))
                table.content = f"**{LEVEL_LABELS[g_level.value]}**\n\n| | m³ |\n|---|---|\n{rows}"
            else:
                a, b = g_a.value, g_b.value
                c = classify(occ[a], occ[b])
                sel = (c > 0) & keep_y & ((c != 3) | g_both.value)
                palette = np.array([(0, 0, 0), rgb(a), rgb(b), BOTH], np.uint8)
                colors = palette[c[sel]]
                table.content = (f"**{LEVEL_LABELS[g_level.value]}**\n\n| | m³ |\n|---|---|\n"
                                 f"| {fleet.label(a)} only | {(c == 1).sum() * v:.2f} |\n| {fleet.label(b)} only | {(c == 2).sum() * v:.2f} |\n"
                                 f"| both | {(c == 3).sum() * v:.2f} |")
            s.scene.add_point_cloud("/diff", pts[sel], colors, point_size=fleet.step * 0.85, point_shape="square")

    for n in names:
        T = pose_matrix(fleet.pose[n])
        h = s.scene.add_transform_controls(f"/gizmo/{n}", scale=0.2, position=T[:3, 3], wxyz=tf.SO3.from_matrix(T[:3, :3]).wxyz,
                                           depth_test=False)
        k = names.index(n)
        s.scene.add_label(f"/gizmo/{n}/label", fleet.label(n), position=(0.0, 0.0, -0.10 - 0.09 * k))

        def moved(_e, n=n, h=h):
            rpy = tf.SO3(np.asarray(h.wxyz)).as_rpy_radians()
            fleet.pose[n] = (*np.asarray(h.position, float), rpy.roll, rpy.pitch, rpy.yaw)
            redraw()

        h.on_update(moved)
        controls[n] = h
    for g in (g_level, g_a, g_b, g_cut, g_both):
        g.on_update(lambda _e: redraw())
    reach = max(float(np.linalg.norm(g.positions[g.mask("reachable")], axis=1).max()) for g in fleet.grids.values())
    centre = np.mean([fleet.pose[n][:3] for n in names], axis=0)

    @s.on_client_connect
    def _(client):
        client.camera.position = tuple(centre + np.array((0.75, 1.9, 0.9)) * reach)
        client.camera.look_at = tuple(centre + np.array((0.0, 0.0, 0.1)))

    redraw()
    print(f"READY http://127.0.0.1:{s.get_port()}/", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("figure")
    f.add_argument("out")
    v = sub.add_parser("view")
    v.add_argument("names", nargs="+")
    v.add_argument("--port", type=int, default=0)
    v.add_argument("--pose", action="append", default=[], help="name=x,y,z (m)")
    a = ap.parse_args(argv)
    if a.cmd == "figure":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        numbers = figure(out)
        (out / "p3-numbers.json").write_text(json.dumps(numbers, indent=1))
        print(json.dumps(numbers, indent=1))
        return 0
    poses = {}
    for spec in a.pose:
        n, vals = spec.split("=")
        x = [float(t) for t in vals.split(",")] + [0.0] * 6
        poses[n] = (*x[:3], 0.0, 0.0, 0.0)
    return view(a.names, a.port, poses)


if __name__ == "__main__":
    sys.exit(main())
