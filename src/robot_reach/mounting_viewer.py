"""Robot mounting height (viser): how high to mount the arm over the belt. `robot_reach.mounting` does the maths.

    uv run --project /home/bam/robot_reach --extra viz python -m robot_reach mounting <map.plane.npz>
    uv run --project /home/bam/robot_reach --extra viz python -m robot_reach mounting --demo     # the toy five-bar, hanging

What it shows, all in the arm's plane (x across the belt, z up, y along the belt):

- **The arm's map**: every reachable cell, coloured by the margin (viridis: yellow = far from singular, dark = near).
- **The belt** at the chosen depth, centred where you put it, and the items passing over it (their height).
- **The targets** across the belt and up the items, coloured by their margin; red where the arm cannot reach.
- **The arm** posed at the worst target (or a belt edge, or the centre).
- **The panel**: belt width, item height, edge inset, belt centre (default: the middle of the arm's
  workspace), and the belt's depth below the arm's origin (default: the best). A curve of coverage and margin
  over every depth, and a table comparing the chosen depth, the best one, and each reference (the rig as built).
"""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

import numpy as np

from .codes import colormap_rgb
from .mounting import Belt, DepthScore, PlaneMap, best, depth_range, score_depth, sweep, target_margins, workspace_centre

BELT = (128, 136, 148)
ITEMS = (226, 150, 60)
UNREACHABLE = (214, 40, 40)
ARM = (40, 40, 48)
BEST = (46, 140, 84)
REFERENCE = (56, 116, 203)
ALONG = 0.6  # m of belt drawn along y
POSE_AT = ("worst target", "left edge", "centre", "right edge")


def _mm(v: float) -> str:
    return f"{v * 1000:.0f}"


def _pct(v: float) -> str:
    return "100%" if v >= 0.9995 else f"{v * 100:.1f}%"


class MountingViewer:
    def __init__(self, plane: PlaneMap, *, host: str = "127.0.0.1", port: int = 0, title: str | None = None):
        self.plane = plane
        self.lock = threading.RLock()
        meta = plane.meta
        self.belt = Belt(width=float(meta.get("belt_width_m", 0.45)), item_height=float(meta.get("item_height_m", 0.065)),
                         centre=workspace_centre(plane))
        self.layer = plane.layer_names[0]
        self.scores: list[DepthScore] = []
        self.depth = 0.0
        self._muted = False
        lo = np.array([plane.across[0], -ALONG / 2, plane.up[0]])
        hi = np.array([plane.across[-1], ALONG / 2, max(plane.up[-1], 0.05)])
        try:
            from viser_3d_viewer import Viewer, ViewerConfig

            cfg = ViewerConfig(host=host, port=port, title=title or f"Robot mounting height · {meta.get('arm', '')}", grid=False,
                               dark_mode="auto", control_width="large", home_target=tuple(map(float, (lo + hi) / 2)),
                               home_distance=1.6, home_direction=(0.35, -1.0, 0.45))
            self.viewer = Viewer(cfg)
            self.server = self.viewer.server
            self.viewer.camera.fit_home(tuple(map(float, lo)), tuple(map(float, hi)), direction=(0.35, -1.0, 0.45), margin=1.1)
        except ImportError:
            import viser

            self.viewer = None
            self.server = viser.ViserServer(host=host, port=port)
        self.url = f"http://{host}:{self.server.get_port()}/"
        self._build_gui()
        self.server.scene.add_frame("/origin", axes_length=0.05, axes_radius=0.003)
        self.server.scene.add_label("/origin/label", "arm origin", position=(0.0, 0.0, 0.03))
        self._draw_map()
        self.resweep(go_best=True)

    # ================================================================== GUI
    def _build_gui(self):
        g, p = self.server.gui, self.plane
        g.add_markdown("**Robot mounting height** — the belt's depth below the arm's origin that reaches the whole belt, "
                       "farthest from singularities. Margin 1 = far from singular, 0 = singular.")
        with g.add_folder("Belt"):
            self.g_width = g.add_slider("Width (mm)", 100, 900, 5, round(self.belt.width * 1000))
            self.g_item = g.add_slider("Item height (mm)", 0, 250, 5, round(self.belt.item_height * 1000),
                                       hint="Targets run from the belt's top up to this height (the tallest item's top)")
            self.g_inset = g.add_slider("Edge inset (mm)", 0, 80, 5, 0, hint="Skip this much at each edge (items never touch the rails)")
        with g.add_folder("Placement"):
            a0, a1 = float(p.across[0]), float(p.across[-1])
            self.g_centre = g.add_slider("Belt centre across (mm)", round(a0 * 1000), round(a1 * 1000), 5,
                                         round(self.belt.centre * 1000), hint="Default: the middle of the arm's widest reachable run")
            self.g_recentre = g.add_button("Centre on the workspace")
            if p.reference_centre is not None:
                self.g_refcentre = g.add_button(f"Rig's centre ({_mm(p.reference_centre)} mm)")
                self.g_refcentre.on_click(lambda _: self._set_centre(float(p.reference_centre)))
            self.g_depth = g.add_slider("Belt depth below origin (mm)", 0, 1000, 2.5, 500)
            self.g_best = g.add_button("Go to the best depth", color="green")
            self.g_layer = g.add_dropdown("Score by", p.layer_names, initial_value=self.layer)
            self.g_pose = g.add_dropdown("Show the arm at", POSE_AT, initial_value=POSE_AT[0])
        self.g_table = g.add_markdown("")
        self.g_curve = None  # built on the first sweep (uPlot needs its data)

        for h in (self.g_width, self.g_item, self.g_inset, self.g_centre):
            h.on_update(lambda _: self._belt_changed())
        self.g_layer.on_update(lambda _: self._layer_changed())
        self.g_depth.on_update(lambda _: self._depth_changed())
        self.g_pose.on_update(lambda _: self._draw_depth())
        self.g_best.on_click(lambda _: self.go_best())
        self.g_recentre.on_click(lambda _: self._set_centre(workspace_centre(self.plane)))

    def _set_centre(self, centre: float):
        self.g_centre.value = round(centre * 1000)  # fires _belt_changed

    def _belt_changed(self):
        if self._muted:
            return
        self.belt = Belt(width=self.g_width.value / 1000, item_height=self.g_item.value / 1000, centre=self.g_centre.value / 1000,
                         edge_inset=self.g_inset.value / 1000)
        self.resweep()

    def _layer_changed(self):
        self.layer = self.g_layer.value
        self._draw_map()
        self.resweep()

    def _depth_changed(self):
        if self._muted:
            return
        self.depth = self.g_depth.value / 1000
        self._draw_depth()

    # ================================================================== maths
    def resweep(self, go_best: bool = False):
        with self.lock:
            depths = depth_range(self.plane, self.belt)
            self.scores = sweep(self.plane, self.belt, depths, self.layer)
            self.best = best(self.scores)
            self._muted = True
            self.g_depth.min, self.g_depth.max = round(depths[0] * 1000, 1), round(depths[-1] * 1000, 1)
            if go_best:
                self.depth = self.best.depth
            self.depth = float(np.clip(self.depth, depths[0], depths[-1]))
            self.g_depth.value = round(self.depth * 1000, 1)
            self._muted = False
            self._draw_depth()

    def go_best(self):
        self.g_depth.value = round(self.best.depth * 1000, 1)  # fires _depth_changed

    def score(self, depth: float) -> DepthScore:
        return score_depth(self.plane, self.belt, depth, self.layer)

    # ================================================================== drawing
    def _draw_map(self):
        p = self.plane
        X, U = np.meshgrid(p.across, p.up)
        ok = p.ok
        pts = np.column_stack([X[ok], np.full(ok.sum(), 0.004), U[ok]]).astype(np.float32)
        m = np.nan_to_num(p.layers[self.layer][ok])
        # WHY dimmed: the targets on the belt use the same colormap at full strength and must stand out from the map
        colors = (colormap_rgb(m).astype(float) * 0.55).astype(np.uint8)
        self.server.scene.add_point_cloud("/map", points=pts, colors=colors, point_size=p.step * 0.95,
                                          point_shape="square")

    def _draw_depth(self):
        with self.lock:
            s, b, d = self.server.scene, self.belt, self.depth
            top = -d
            # WHY behind the plane (y > 0): from the front a belt through the plane hides the targets and the map on it
            s.add_box("/belt", color=BELT, dimensions=(b.width, ALONG, 0.03), position=(b.centre, ALONG / 2 + 0.01, top - 0.015))
            if b.item_height > 0:
                s.add_box("/items", color=ITEMS, dimensions=(b.width - 2 * b.edge_inset, ALONG * 0.6, b.item_height),
                          position=(b.centre, ALONG * 0.3 + 0.01, top + b.item_height / 2), opacity=0.25)
            xs, ys, ok, m = target_margins(self.plane, b, d, self.layer)
            colors = np.where(ok[:, None], colormap_rgb(m), np.array(UNREACHABLE, np.uint8))
            pts = np.column_stack([xs, np.full(len(xs), -0.01), ys]).astype(np.float32)
            s.add_point_cloud("/targets", points=pts, colors=colors.astype(np.uint8), point_size=0.007, point_shape="circle")
            # the belt's cross-section in the plane: its top, and a tick at each edge up to the item height
            l, r = b.centre - b.width / 2, b.centre + b.width / 2
            tick = max(b.item_height, 0.03)
            seg = np.array([[[l, -0.02, top], [r, -0.02, top]], [[l, -0.02, top], [l, -0.02, top + tick]],
                            [[r, -0.02, top], [r, -0.02, top + tick]]], np.float32)
            s.add_line_segments("/belt_section", points=seg, colors=np.array((235, 235, 240), np.uint8), line_width=3.0)
            sc = self.score(d)
            self._draw_arm(sc)
            self._draw_lines()
            self._draw_table(sc)
            self._draw_curve()

    def _arm_target(self, sc: DepthScore) -> tuple[float, float]:
        b, top = self.belt, -self.depth
        half = b.width / 2 - b.edge_inset
        which = self.g_pose.value
        if which == "left edge":
            return b.centre - half, top
        if which == "right edge":
            return b.centre + half, top
        if which == "centre" or not np.isfinite(sc.worst_at[0]):
            return b.centre, top
        return sc.worst_at

    def _draw_arm(self, sc: DepthScore):
        s, p = self.server.scene, self.plane
        x, u = self._arm_target(sc)
        s.add_icosphere("/target", radius=0.012, color=(255, 80, 160), position=(x, -0.02, u))
        pose = p.pose_at(x, u)
        if pose is None or not p.skeleton_links:
            return
        segs = [(pose[a], pose[c]) for chain in p.skeleton_links for a, c in zip(chain[:-1], chain[1:])]
        segs = [(a, c) for a, c in segs if np.isfinite(a).all() and np.isfinite(c).all()]
        if not segs:
            return
        pts = np.array([[[a[0], -0.03, a[1]], [c[0], -0.03, c[1]]] for a, c in segs], np.float32)
        s.add_line_segments("/arm", points=pts, colors=np.array(ARM, np.uint8), line_width=5.0)
        joints = np.unique(pts.reshape(-1, 3), axis=0)
        s.add_point_cloud("/arm_joints", points=joints, colors=np.array((235, 235, 240), np.uint8), point_size=0.014,
                          point_shape="circle")

    def _draw_lines(self):
        s, p = self.server.scene, self.plane
        a0, a1 = float(p.across[0]), float(p.across[-1])
        lines = [("best", self.best.depth, BEST)] + [(k, v, REFERENCE) for k, v in p.reference.items()]
        for i, (name, depth, color) in enumerate(lines):
            s.add_line_segments(f"/lines/{i}", points=np.array([[[a0, -0.005, -depth], [a1, -0.005, -depth]]], np.float32),
                                colors=np.array(color, np.uint8), line_width=1.5)
            s.add_label(f"/lines/{i}/label", f"{name} {_mm(depth)} mm", position=(a1 if i == 0 else a0, -0.005, -depth))

    def _rows(self, sc: DepthScore) -> list[tuple[str, DepthScore]]:
        rows = [("**chosen**", sc), ("best", self.score(self.best.depth))]
        rows += [(k, self.score(v)) for k, v in self.plane.reference.items()]
        return rows

    def _draw_table(self, sc: DepthScore):
        ref = next(iter(self.plane.reference.values()), None)
        head = "| | depth mm | arm vs ref mm | covers | full width mm | worst | mean |\n|---|---|---|---|---|---|---|\n"
        body = ""
        for name, r in self._rows(sc):
            delta = "—" if ref is None else f"{(r.depth - ref) * 1000:+.0f}"
            body += (f"| {name} | {_mm(r.depth)} | {delta} | {_pct(r.coverage)} | {_mm(r.covered_width)} | "
                     f"{r.worst:.2f} | {r.mean:.2f} |\n")
        b = self.belt
        note = (f"\n\nBelt {_mm(b.width)} mm wide, centre {_mm(b.centre)} mm across, items up to {_mm(b.item_height)} mm. "
                "*Arm vs ref* > 0: the belt sits lower than the reference = mount the arm that much higher. "
                f"*Full width*: the widest belt (same centre) the arm reaches everywhere. Margin: {self.layer}, "
                "worst / mean over the reachable targets.")
        if self.best.coverage < 1:
            note += f"\n\n**No depth reaches the whole belt** — the most is {self.best.coverage * 100:.1f} % at {_mm(self.best.depth)} mm."
        self.g_table.content = head + body + note

    def _draw_curve(self):
        """Coverage and margin over every depth (uPlot, native in viser: no image round trip). Dots: the best depth
        (green) and the chosen one (pink), on the worst-margin curve."""
        from viser import uplot

        d = np.array([sc.depth for sc in self.scores]) * 1000
        worst = np.array([sc.worst for sc in self.scores])
        chosen = np.full(len(d), np.nan)
        chosen[int(np.argmin(np.abs(d - self.depth * 1000)))] = worst[int(np.argmin(np.abs(d - self.depth * 1000)))]
        best_dot = np.full(len(d), np.nan)
        best_dot[int(np.argmin(np.abs(d - self.best.depth * 1000)))] = self.best.worst
        data = (d, np.array([sc.coverage for sc in self.scores]), worst, np.array([sc.mean for sc in self.scores]), best_dot, chosen)
        if self.g_curve is not None:
            self.g_curve.data = data
            return
        dot = lambda color: uplot.Series(label=None, stroke=color, width=0, points=uplot.Series_Points(show=True, size=9, fill=color))
        self.g_curve = self.server.gui.add_uplot(
            data,
            (uplot.Series(label="depth mm"),
             uplot.Series(label="covers", stroke="#888888", width=2),
             uplot.Series(label="worst margin", stroke="#3b528b", width=2),
             uplot.Series(label="mean margin", stroke="#5ec962", width=1.5, dash=(6, 4)),
             {**dot("#2e8c54"), "label": "best"}, {**dot("#ff50a0"), "label": "chosen"}),
            title="Every depth (mm below origin)",
            scales={"x": uplot.Scale(time=False, auto=True), "y": uplot.Scale(range=(0.0, 1.02))},
            aspect=1.6,
        )


def demo_plane() -> PlaneMap:
    """The toy five-bar hung upside down over a 300 mm belt (robot_reach.robots.five_bar; illustrative)."""
    import dataclasses

    from .mounting import plane_map_from_arm
    from .robots import five_bar

    plane = plane_map_from_arm(five_bar(), np.arange(-0.45, 0.4501, 0.005), np.arange(-0.55, 0.0501, 0.005), hanging=True)
    return dataclasses.replace(plane, meta={**plane.meta, "belt_width_m": 0.30, "item_height_m": 0.05})


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="robot_reach mounting", description="Robot mounting height over a belt")
    ap.add_argument("plane", nargs="?", type=Path, help="a *.plane.npz written by an arm's adapter (PlaneMap.save)")
    ap.add_argument("--demo", action="store_true", help="the toy five-bar instead of a file")
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-view", action="store_true", help="print the best depth and exit")
    a = ap.parse_args(argv)
    if a.demo or a.plane is None:
        plane = demo_plane()
    else:
        plane = PlaneMap.load(a.plane)
    belt = Belt(width=float(plane.meta.get("belt_width_m", 0.45)), item_height=float(plane.meta.get("item_height_m", 0.065)),
                centre=workspace_centre(plane))
    top = best(sweep(plane, belt))
    print(f"{plane.meta.get('arm', 'arm')}: belt {_mm(belt.width)} mm centred {_mm(belt.centre)} mm across -> best depth "
          f"{_mm(top.depth)} mm, covers {top.coverage * 100:.1f} %, full width {_mm(top.covered_width)} mm, worst margin {top.worst:.2f}",
          flush=True)
    for name, depth in plane.reference.items():
        r = score_depth(plane, belt, depth)
        print(f"  {name} {_mm(depth)} mm: covers {r.coverage * 100:.1f} %, full width {_mm(r.covered_width)} mm, worst {r.worst:.2f}")
    if a.no_view:
        return 0
    viewer = MountingViewer(plane, host=a.host, port=a.port)
    print(f"READY {viewer.url}", flush=True)
    threading.Event().wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
