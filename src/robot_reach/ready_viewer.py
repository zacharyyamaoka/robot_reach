"""Ready / rest pose explorer (viser): the weights are sliders, the arm sits at the best pose.

    uv run --project /home/bam/robot_reach --extra viz python -m robot_reach ready ur5e_belt

What it shows (`robot_reach.ready` does the maths; this file only draws it):

- **The arm** at the pose ranked first (or any rank: the Rank slider, Prev / Next), the belt, the items
  passing at the item height, the overhead camera.
- **Every item's numbers**: a label over each item with the hand's distance and the time to hover over it.
- **The candidates**: every pose that passes, as a dot at its hand, coloured by the score (or one metric).
- **A heat map** on the belt: per cell, the best score of any pose whose hand is over it.
- **What the camera loses**: the belt points the arm hides, red on the belt and in the camera panel.
- **The panel**: the preset (ready / rest), a slider per weight, the item height and the wanted gap
  (each re-scores the whole table in ~50 ms, no re-sampling), the pose's numbers per metric (value,
  cost 0..1, weight, how much of the score it cost), its joints in degrees, the top ten and why
  candidates failed.
"""

from __future__ import annotations

import argparse
import html
import math
import threading
from pathlib import Path

import numpy as np

from .codes import DEFAULT_COLORMAP, colormap_rgb
from .goals import occlusion_mask
from .ready import LABELS, METRICS, PRESETS, UNITS, PoseTable, Scores, readiness_times, score, zone_configurations

BELT = (128, 136, 148)
ITEM = (226, 150, 60)
PEDESTAL = (150, 156, 166)
HIDDEN = (214, 40, 40)
SEEN = (46, 140, 84)
FAILED = (190, 194, 200)
SCORE = "Score"
ITEM_GRID = 4


def _wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    from robot_msgs.geometry.rotations import quat_from_matrix, xyzw_to_wxyz

    return tuple(float(v) for v in xyzw_to_wxyz(quat_from_matrix(np.asarray(R, float))))


def _source(src: str) -> str:
    """A candidate's source in words: 'hand' = IK over the belt, 'joint' = a joint sample, 'named:x' = today's named pose x, ..."""
    kind, _, rest = src.partition(":")
    words = {"hand": "IK over the belt", "joint": "a joint sample", "named": "the named pose", "refine": "a local search around",
             "solved_1121": "the 2026-11-21 solve of", "variant": "a hand-written variant:"}
    return f"{words.get(kind, kind)} {rest}".strip()


def _fmt(metric: str, value: float) -> str:
    if not np.isfinite(value):
        return "∞" if metric == "clearance" else "—"
    return {"readiness": f"{value:.2f}", "energy": f"{value:.1f}"}.get(metric, f"{value:.0f}")


class ReadyViewer:
    def __init__(self, arm, table: PoseTable, *, preset: str = "ready", host: str = "127.0.0.1", port: int = 0, title: str | None = None,
                 pedestal: bool = True, item_targets=None, clearance: float = 0.05, anchors: dict | None = None,
                 joint_labels: dict | None = None):
        """`pedestal`: draw a post under the arm's base (a UR on a stand); `item_targets(zone_at_item_height, grid)` ->
        (q (K, S, dof), valid (K, S)) the hovers the item labels are timed to (default: the arm's IK, tool down)."""
        self.arm, self.table, self.zone, self.camera = arm, table, table.zone, table.camera
        self.pedestal = pedestal
        self.joint_labels = joint_labels or {}  # joint name -> what people call it (revolute_6 -> J2)
        self.anchors = anchors or {}  # {preset: {metric: (best, worst)}}: the arm's frozen scales per preset
        self.item_targets = item_targets or (lambda z, grid: zone_configurations(arm, z, grid=grid))
        self.lock = threading.RLock()
        self.weights = dict(PRESETS[preset])
        self._last_preset = preset
        self.item_height = self.zone.item_height
        self.clearance = clearance
        self.rank = 0
        self.scores: Scores | None = None
        self._muted = False
        self._item_ws = None  # (item height, K, S, dof, valid) cache for the item labels
        z = self.zone
        a, c = z.axes
        self.R_zone = np.column_stack([c, a, z.up])  # x across, y along, z the belt's normal
        centre = np.asarray(z.centre, float)
        # WHY framed from the cell itself (zone corners, the arm's base, where passing hands sit, the camera) and not fixed numbers:
        # a UR on a stand and a five-bar hung over the belt live at very different heights
        hands = table.hand[table.ok & np.all(np.isfinite(table.hand), axis=1)]
        pts = [z.points(0.0, grid=2), np.zeros((1, 3))]
        if len(hands):
            pts.append(np.percentile(hands, [10, 90], axis=0))
        if self.camera is not None:
            pts.append(np.asarray(self.camera.position, float)[None])
        box = np.concatenate(pts)
        lo, hi = box.min(0), box.max(0)
        target = (lo + hi) / 2
        try:
            from viser_3d_viewer import Viewer, ViewerConfig

            cfg = ViewerConfig(host=host, port=port, title=title or f"Ready pose · {arm.name}", grid=False, dark_mode="auto",
                               control_width="large", home_target=tuple(map(float, target)), home_distance=float(max(0.8, 1.6 * np.linalg.norm(hi - lo))),
                               home_direction=(1.0, -0.9, 1.1))
            self.viewer = Viewer(cfg)
            self.server = self.viewer.server
            self.viewer.camera.fit_home(tuple(map(float, lo)), tuple(map(float, hi)), direction=(1.0, -0.9, 1.1), margin=1.35)
        except ImportError:
            import viser

            self.viewer = None
            self.server = viser.ViserServer(host=host, port=port)
        self.url = f"http://{host}:{self.server.get_port()}/"
        self._build_scene()
        self._build_arm()
        self._build_gui()
        self.rescore()

    # ================================================================== scene
    def _build_scene(self):
        s, z = self.server.scene, self.zone
        s.add_box("/scene/belt", color=BELT, dimensions=(z.width, z.length + 0.3, 0.04), wxyz=_wxyz(self.R_zone),
                  position=tuple(map(float, np.asarray(z.centre) - 0.02 * z.up)))
        if self.pedestal:
            s.add_box("/scene/pedestal", color=PEDESTAL, dimensions=(0.16, 0.16, 0.7), position=(0.0, 0.0, -0.35 - 0.001), opacity=0.8)
        if self.camera is not None:
            cam = np.asarray(self.camera.position, float)
            look = np.asarray(self.camera.look, float) if self.camera.look is not None else np.asarray(z.centre) - cam
            look /= np.linalg.norm(look)
            ref = np.array([0.0, 1.0, 0.0]) if abs(look[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            x = np.cross(ref, look)
            x /= np.linalg.norm(x)
            R = np.column_stack([x, np.cross(look, x), look])
            span = max(z.length, z.width) * 1.15
            fov = 2 * math.atan(0.5 * span / max(np.linalg.norm(np.asarray(z.centre) - cam), 1e-3))
            s.add_camera_frustum("/scene/camera", fov=fov, aspect=z.length / z.width, scale=float(0.12 * np.linalg.norm(np.asarray(z.centre) - cam)), thickness=0.004,
                                 color=(56, 116, 203),
                                 wxyz=_wxyz(R), position=tuple(map(float, cam)))
            s.add_label("/scene/camera_label", self.camera.name, position=tuple(map(float, cam + [0, 0, 0.05])))
        self.region = z.points(0.0, grid=max(z.grid * 2, 12))
        self.h_items = []

    def _build_arm(self):
        s = self.server.scene
        self.h_mesh = []
        for i, m in enumerate(self.arm.meshes):
            if m.draw and m.faces is not None:
                h = s.add_mesh_simple(f"/arm/mesh_{i}", np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32),
                                      color=m.color or (180, 186, 196), flat_shading=False)
                self.h_mesh.append((i, h))
        self.h_tcp = s.add_frame("/arm/tcp", axes_length=0.06, axes_radius=0.004)

    # ================================================================== GUI
    def _build_gui(self):
        g = self.server.gui
        self.g_preset = g.add_dropdown("Preset", ("ready", "rest", "custom"), initial_value=self._last_preset,
                                       hint="ready: near every item, clear of items and camera. rest: low holding energy first.")
        self.g_preset.on_update(lambda _e: self._on_preset())
        self.g_score = g.add_html("")
        with g.add_folder("Pose"):
            self.g_rank = g.add_slider("Rank", min=1, max=50, step=1, initial_value=1, hint="1 = the best pose; step through the runners-up")
            self.g_rank.on_update(lambda _e: self._on_rank())
            step = g.add_button_group("Step", ("◀ Prev", "Next ▶"))
            step.on_click(lambda e: self._step(-1 if e.target.value.startswith("◀") else 1))
            self.g_values = g.add_html("")
        with g.add_folder("Weights"):
            self.g_w = {}
            for m in METRICS:
                h = g.add_slider(LABELS[m], min=0.0, max=5.0, step=0.1, initial_value=float(self.weights.get(m, 0.0)),
                                 hint=f"weight on '{m}' (0 = ignored)")
                h.on_update(lambda _e, m=m: self._on_weight(m))
                self.g_w[m] = h
        with g.add_folder("Items"):
            self.g_h = g.add_slider("Item height (mm)", min=0, max=300, step=5, initial_value=round(1e3 * self.item_height),
                                    hint="the tallest item passing: the arm must clear it")
            self.g_h.on_update(lambda _e: self._on_scene())
            self.g_gap = g.add_slider("Wanted gap (mm)", min=0, max=200, step=5, initial_value=round(1e3 * self.clearance),
                                      hint="the gap over the items at which 'clear of passing items' costs nothing")
            self.g_gap.on_update(lambda _e: self._on_scene())
            self.g_labels = g.add_checkbox("Label every item", initial_value=True)
            self.g_labels.on_update(lambda _e: self._draw_items())
        with g.add_folder("Show"):
            self.g_color = g.add_dropdown("Colour by", (SCORE, *[LABELS[m] for m in METRICS]), initial_value=SCORE,
                                          hint="the candidates and the heat map: the score, or one metric's cost (bright = good)")
            self.g_color.on_update(lambda _e: self._draw_candidates())
            self.g_cands = g.add_slider("Best candidates shown", min=0, max=3000, step=50, initial_value=300,
                                        hint="a dot at the hand of each of the N best passing poses (0 = none)")
            self.g_cands.on_update(lambda _e: self._draw_candidates())
            self.g_failed = g.add_checkbox("Failed candidates", initial_value=False)
            self.g_failed.on_update(lambda _e: self._draw_candidates())
            self.g_heat = g.add_checkbox("Heat map on the belt", initial_value=True)
            self.g_heat.on_update(lambda _e: self._draw_candidates())
            self.g_hidden = g.add_checkbox("What the camera loses", initial_value=True)
            self.g_hidden.on_update(lambda _e: self._draw_pose())
            self.g_legend = g.add_html("")
        with g.add_folder("Camera view", expand_by_default=True):
            # WHY html and not add_image: replacing a GUI image faster than the browser loads it revokes its blob
            # URL mid-load (seen in headless review: net::ERR_FILE_NOT_FOUND); a grid of divs has no blob
            self.g_cam = g.add_html("")
        with g.add_folder("Top ten", expand_by_default=False):
            self.g_top = g.add_html("")
        with g.add_folder("Why candidates failed", expand_by_default=False):
            self.g_fail = g.add_html("")
        with g.add_folder("Assumptions", expand_by_default=False):
            g.add_html("<small>" + "<br>".join(html.escape(n) for n in self.table.notes) + "</small>")

    # ================================================================== events
    def _on_preset(self):
        name = self.g_preset.value
        if name == "custom":
            return
        self._muted = True
        try:
            for m, h in self.g_w.items():
                h.value = float(PRESETS[name].get(m, 0.0))
        finally:
            self._muted = False
        self.weights = dict(PRESETS[name])
        self._last_preset = name
        self.rescore()

    def _on_weight(self, m: str):
        if self._muted:
            return
        self.weights = {k: float(h.value) for k, h in self.g_w.items()}
        preset = PRESETS.get(self.g_preset.value)
        if preset is not None and any(abs(self.weights[k] - preset.get(k, 0.0)) > 1e-9 for k in METRICS):
            self._muted = True
            self.g_preset.value = "custom"
            self._muted = False
        self.rescore()

    def _on_scene(self):
        self.item_height = 1e-3 * float(self.g_h.value)
        self.clearance = 1e-3 * float(self.g_gap.value)
        self.rescore()

    def _on_rank(self):
        if self._muted:
            return
        self.rank = int(self.g_rank.value) - 1
        self._draw_pose()

    def _step(self, d: int):
        n = len(self.scores.order) if self.scores is not None else 0
        if n:
            self.g_rank.value = int(np.clip(self.rank + d, 0, min(n, 50) - 1)) + 1

    # ================================================================== maths -> drawing
    def set_weights(self, weights: dict, *, item_height: float | None = None):
        """Script hook (tests, headless checks): set the sliders and re-score."""
        self._muted = True
        try:
            for m, h in self.g_w.items():
                h.value = float(weights.get(m, 0.0))
            if item_height is not None:
                self.g_h.value = round(1e3 * item_height)
                self.item_height = item_height
        finally:
            self._muted = False
        self.weights = {m: float(weights.get(m, 0.0)) for m in METRICS}
        self.rescore()

    def rescore(self):
        with self.lock:
            self.scores = score(self.table, self.weights, item_height=self.item_height, clearance=self.clearance,
                                anchors=self.anchors.get(self.g_preset.value if self.g_preset.value != "custom" else self._last_preset))
            n = len(self.scores.order)
            self._muted = True
            self.g_rank.max = max(2, min(n, 50))
            self.g_rank.value = 1
            self._muted = False
            self.rank = 0
            self._draw_candidates()
            self._draw_pose()
            self._draw_tables()

    def _colour_values(self) -> tuple[np.ndarray, str]:
        sc = self.scores
        key = self.g_color.value
        if key == SCORE:
            return sc.total, "score (1 = best)"
        m = next(k for k in METRICS if LABELS[k] == key)
        return 1.0 - sc.cost[m], f"{LABELS[m].lower()} (1 = best)"

    def _draw_candidates(self):
        s, sc, t = self.server.scene, self.scores, self.table
        if sc is None:
            return
        vals, what = self._colour_values()
        ok = sc.passed & np.isfinite(vals)
        hand = t.hand
        n_show = int(self.g_cands.value)
        if n_show and ok.any():
            idx = np.flatnonzero(ok)
            idx = idx[np.argsort(-vals[idx], kind="stable")][:n_show][::-1]  # the N best, best drawn last (on top)
            pts = hand[idx].astype(np.float32)
            rgb = colormap_rgb(vals[idx], 0.0, 1.0, DEFAULT_COLORMAP)
            s.add_point_cloud("/marks/candidates", pts, rgb.astype(np.uint8), point_size=0.009, point_shape="circle")
        else:
            s.add_point_cloud("/marks/candidates", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), point_size=0.01, visible=False)
        bad = ~sc.passed & np.all(np.isfinite(hand), axis=1)
        if self.g_failed.value and bad.any():
            s.add_point_cloud("/marks/failed", hand[bad].astype(np.float32), np.array(FAILED, np.uint8), point_size=0.005)
        else:
            s.add_point_cloud("/marks/failed", np.zeros((0, 3), np.float32), np.array(FAILED, np.uint8), point_size=0.005, visible=False)
        # heat map: the best value per cell over the belt and a margin around it
        if self.g_heat.value and ok.any():
            cell = 0.06  # the candidate grid's spacing (ready.candidates hand_step): finer cells leave empty stripes
            z = self.zone
            local = z.local(hand[ok])
            # WHY clipped to the belt and a hand's width around it: the heat map answers "where over the belt
            # should the hand wait"; rest poses far from the belt are the candidates' dots, not tiles
            near = (np.abs(local[:, 0]) <= z.length / 2 + 0.1) & (np.abs(local[:, 1]) <= z.width / 2 + 0.1)
            la = np.floor(local[near, 0] / cell).astype(int)
            lc = np.floor(local[near, 1] / cell).astype(int)
            # WHY the best-scoring pose's value, not the cell's max of the shown metric: "if the hand waits here, how
            # does it do on X" - a max of occlusion alone is 1 almost everywhere (some pose there always hides nothing)
            total = np.nan_to_num(self.scores.total[ok][near], nan=-np.inf)
            best: dict[tuple[int, int], float] = {}
            top: dict[tuple[int, int], float] = {}
            for i, j, v, t in zip(la, lc, vals[ok][near], total):
                if t > top.get((i, j), -np.inf):
                    top[(i, j)] = float(t)
                    best[(i, j)] = float(v)
            keys = np.array(list(best.keys()), float).reshape(-1, 2)
            a, c = z.axes
            centres = (np.asarray(z.centre) + ((keys[:, 0] + 0.5) * cell)[:, None] * a + ((keys[:, 1] + 0.5) * cell)[:, None] * c
                       + np.array([0.0, 0.0, 0.004]))
            rgb = colormap_rgb(np.array(list(best.values())), 0.0, 1.0, DEFAULT_COLORMAP)
            s.add_point_cloud("/marks/heat", centres.astype(np.float32), rgb.astype(np.uint8), point_size=cell * 0.95, point_shape="square")
        else:
            s.add_point_cloud("/marks/heat", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), point_size=0.04, visible=False)
        ramp = "".join(f"rgb({r},{g},{b}) {100 * k / 16:.0f}%," for k, (r, g, b) in
                       enumerate(colormap_rgb(np.linspace(0, 1, 17), 0, 1, DEFAULT_COLORMAP)))[:-1]
        self.g_legend.content = (f"<div style='font-size:12px'>Colour: {html.escape(what)}"
                                 f"<div style='height:10px;border-radius:3px;background:linear-gradient(90deg,{ramp})'></div>"
                                 "<div style='display:flex;justify-content:space-between'><span>0 worst</span><span>1 best</span></div>"
                                 "<small>Dots: the hands of the best poses. Heat map: per 60 mm cell of the belt, the best-scoring pose whose hand "
                                 "is over it, coloured by the value chosen above.</small></div>")

    def current(self) -> int | None:
        sc = self.scores
        if sc is None or self.rank >= len(sc.order):
            return None
        return int(sc.order[self.rank])

    def _draw_pose(self):
        i = self.current()
        s = self.server.scene
        if i is None:
            self.g_score.content = "<div style='color:rgb(214,40,40);font-weight:600'>No candidate passes the gates.</div>"
            return
        q = self.table.q[i]
        if self.h_mesh:
            T = np.asarray(self.arm.mesh_poses(q[None]), float)[0]
            with self.server.atomic():
                for k, h in self.h_mesh:
                    h.position = tuple(map(float, T[k, :3, 3]))
                    h.wxyz = _wxyz(T[k, :3, :3])
        tcp = self.table.tcp[i]
        self.h_tcp.position = tuple(map(float, tcp[:3, 3]))
        self.h_tcp.wxyz = _wxyz(tcp[:3, :3])
        # what the camera loses
        hidden = np.zeros(len(self.region), bool)
        if self.camera is not None:
            S = self.arm.surface(q[None], max_per_mesh=None)[0]
            S = S[np.all(np.isfinite(S), axis=1)]
            hidden = occlusion_mask(self.camera, self.region, S)
        lift = np.array([0.0, 0.0, 0.012])
        if self.g_hidden.value and self.camera is not None:
            rgb = np.where(hidden[:, None], np.array(HIDDEN), np.array(SEEN)).astype(np.uint8)
            s.add_point_cloud("/marks/hidden", (self.region + lift).astype(np.float32), rgb, point_size=0.016, point_shape="circle")
        else:
            s.add_point_cloud("/marks/hidden", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), point_size=0.01, visible=False)
        self._camera_image(hidden)
        self._draw_items()
        self._draw_values(i)

    def _camera_image(self, hidden: np.ndarray):
        if self.camera is None:
            return
        n = max(self.zone.grid * 2, 12)
        grid = hidden.reshape(n, n)  # rows along the belt, columns across it
        cells = "".join(f"<div style='background:{'rgb(214,40,40)' if v else 'rgba(150,158,170,.35)'}'></div>" for v in grid.ravel())
        self.g_cam.content = (
            f"<div style='font-size:12px'>The belt from the camera: <b style='color:rgb(214,40,40)'>red</b> = hidden by the arm "
            f"({100 * hidden.mean():.0f}%)</div>"
            f"<div style='display:grid;grid-template-columns:repeat({n},1fr);gap:1px;width:200px;aspect-ratio:{self.zone.width / self.zone.length:.3f};"
            f"margin:4px 0'>{cells}</div><small>↕ along the belt · ↔ across it</small>")

    def _item_times(self, q: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Seconds from q to a tool-down hover over each item (fastest branch, slowest joint)."""
        h = round(self.item_height, 4)
        if self._item_ws is None or self._item_ws[0] != h:
            import dataclasses

            z = dataclasses.replace(self.zone, item_height=h)
            ws_q, ws_ok = self.item_targets(z, ITEM_GRID)
            self._item_ws = (h, ws_q, ws_ok)
        _, ws_q, ws_ok = self._item_ws
        out = np.full(len(pts), np.nan)
        for k in range(len(pts)):
            t, _ = readiness_times(self.arm, q[None], ws_q[k : k + 1], ws_ok[k : k + 1])
            out[k] = t[0]
        return out

    def _draw_items(self):
        i = self.current()
        if i is None:
            return
        s, z = self.server.scene, self.zone
        h = max(self.item_height, 0.004)
        pts = z.points(0.0, ITEM_GRID)
        hand = self.table.hand[i]
        tops = pts + h * z.up
        dist = np.linalg.norm(tops - hand, axis=1)
        times = self._item_times(self.table.q[i], pts)
        for k, p in enumerate(pts):
            s.add_box(f"/items/box_{k}", color=ITEM, dimensions=(0.05, 0.05, h), wxyz=_wxyz(self.R_zone),
                      position=tuple(map(float, p + z.up * h / 2)))
            text = f"{1e3 * dist[k]:.0f} mm · {times[k]:.2f} s" if np.isfinite(times[k]) else f"{1e3 * dist[k]:.0f} mm · unreachable"
            s.add_label(f"/items/label_{k}", text, position=tuple(map(float, tops[k] + [0, 0, 0.02])), visible=bool(self.g_labels.value))
        self.item_values = {"distance_m": dist, "time_s": times}

    def _draw_values(self, i: int):
        sc = self.scores
        row = sc.row(i)
        total = float(sc.total[i])
        src = str(self.table.source[i])
        self.g_score.content = (
            f"<div style='display:flex;gap:16px;align-items:baseline'><div><div style='font-size:12px;opacity:.7'>Score</div>"
            f"<div style='font-size:26px;font-weight:600'>{total:.3f}</div></div>"
            f"<div style='font-size:12px'>rank {self.rank + 1} of {len(sc.order)} passing · {len(self.table) - len(sc.order)} failed"
            f"<br>from {html.escape(_source(src))}</div></div>")
        rows = []
        for m in METRICS:
            r = row[m]
            bar = max(0.0, min(1.0, r["cost"])) * 100 if np.isfinite(r["cost"]) else 0
            rows.append(
                f"<tr><td>{html.escape(LABELS[m])}</td><td style='text-align:right;white-space:nowrap'>{_fmt(m, r['value'])} {r['unit']}</td>"
                f"<td style='width:70px'><div style='background:rgba(127,127,127,.2);height:8px;border-radius:2px'>"
                f"<div style='width:{bar:.0f}%;height:8px;border-radius:2px;background:rgb(214,120,40)'></div></div></td>"
                f"<td style='text-align:right'>×{r['weight']:g}</td><td style='text-align:right'>−{r['penalty']:.3f}</td></tr>")
        joints = " · ".join(f"{self.joint_labels.get(n, n.replace('_joint', ''))} {math.degrees(v):.1f}°"
                            for n, v in zip(self.table.joint_names, self.table.q[i]))
        p = self.table.hand[i]
        self.g_values.content = (
            "<table style='width:100%;font-size:12px;border-collapse:collapse'><tr style='opacity:.7'><td>metric</td><td style='text-align:right'>value</td>"
            "<td>cost</td><td style='text-align:right'>weight</td><td style='text-align:right'>score lost</td></tr>" + "".join(rows) + "</table>"
            f"<div style='font-size:12px;margin-top:6px'><b>Hand</b> x {1e3 * p[0]:.0f} · y {1e3 * p[1]:.0f} · z {1e3 * p[2]:.0f} mm"
            f"<br><b>Joints</b> {html.escape(joints)}</div>")

    def _draw_tables(self):
        sc, t = self.scores, self.table
        rows = []
        for r, i in enumerate(sc.order[:10]):
            p = t.hand[i]
            rows.append(f"<tr><td>{r + 1}</td><td>{sc.total[i]:.3f}</td><td>{1e3 * p[0]:.0f}, {1e3 * p[1]:.0f}, {1e3 * p[2]:.0f}</td>"
                        f"<td>{_fmt('readiness', sc.raw['readiness'][i])} s</td><td>{100 * sc.raw['occlusion'][i]:.0f}%</td>"
                        f"<td>{sc.raw['energy'][i]:.1f}</td></tr>")
        self.g_top.content = ("<table style='width:100%;font-size:12px'><tr style='opacity:.7'><td>#</td><td>score</td><td>hand mm</td>"
                              f"<td>ready</td><td>hidden</td><td>{sc.energy_unit}</td></tr>" + "".join(rows) + "</table>")
        fails = sc.failures()
        self.g_fail.content = "<div style='font-size:12px'>" + "<br>".join(f"{html.escape(k)}: {v}" for k, v in fails.items()) + "</div>"


# ====================================================================== CLI
def load_or_measure(spec: str = "ur5e_belt", table_path: Path | None = None, fresh: bool = False, joint_samples: int = 3000):
    """(arm, table) for an example: the saved table when its file exists (and not `fresh`), else measured and saved."""
    import time

    from .examples import READY_EXAMPLES
    from .ready import candidates, measure

    if spec not in READY_EXAMPLES:
        raise SystemExit(f"ready: {spec!r} is not an example ({', '.join(READY_EXAMPLES)})")
    arm, zone, camera = READY_EXAMPLES[spec]()
    path = table_path or Path(__file__).resolve().parents[2] / "out" / "ready" / f"{spec}.ready.npz"
    if path.exists() and not fresh:
        try:
            table = PoseTable.load(path)
            print(f"ready: reused {path} ({len(table)} candidates)", flush=True)
            return arm, table
        except Exception as exc:  # stale schema -> measure again
            print(f"ready: re-measuring ({exc})", flush=True)
    t0 = time.perf_counter()
    Q, src = candidates(arm, zone, joint_samples=joint_samples)
    print(f"ready: {len(Q)} candidates, measuring ...", flush=True)
    table = measure(arm, zone, camera, Q, src)
    table.save(path)
    print(f"ready: measured in {time.perf_counter() - t0:.0f} s -> {path}", flush=True)
    return arm, table


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="robot_reach ready", description="Ready / rest pose explorer")
    ap.add_argument("spec", nargs="?", default="ur5e_belt")
    ap.add_argument("--preset", default="ready", choices=sorted(PRESETS))
    ap.add_argument("--table", type=Path, help="the measured candidates (.ready.npz); measured and saved here when missing")
    ap.add_argument("--fresh", action="store_true", help="re-measure even when the table exists")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-view", action="store_true", help="print the best pose per preset and exit")
    a = ap.parse_args(argv)
    arm, table = load_or_measure(a.spec, a.table, a.fresh)
    from .ready import pick

    for name, w in PRESETS.items():
        p = pick(table, score(table, w))
        if p is None:
            print(f"{name}: no candidate passes")
            continue
        vals = ", ".join(f"{m} {_fmt(m, v['value'])} {UNITS[m]}" for m, v in p.values.items())
        print(f"{name}: score {p.score:.3f} · joints (deg) {p.joint_deg()} · {vals}", flush=True)
    if a.no_view:
        return 0
    viewer = ReadyViewer(arm, table, preset=a.preset, host=a.host, port=a.port)
    print(f"READY {viewer.url}", flush=True)
    threading.Event().wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
