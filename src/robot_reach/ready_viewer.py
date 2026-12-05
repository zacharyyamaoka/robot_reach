"""Ready / rest pose explorer (viser): the weights are sliders, the arm sits at the best pose.

    uv run --project /home/bam/robot_reach --extra viz python -m robot_reach ready ur5e_belt
    python -m robot_reach ready /abs/study.py:study     # an arm's own study (a ReadyStudy factory; file.py:func or module:func)

What it shows (`robot_reach.ready` does the maths; this file only draws it):

- **The arm** at the pose ranked first (or any rank: the Rank slider, Prev / Next), the belt, the items
  passing at the item height, the overhead camera.
- **Every item's numbers**: a label over each item with the hand's distance and the time to hover over it.
- **The candidates**: the passing poses of a rank range (default the best 100), a dot at each hand, coloured by the
  score (or one metric) on inferno stretched over the ranks shown.
- **A heat map** on the belt: per cell, the best score of any pose whose hand is over it.
- **The camera** (one folder): its frustum, where it is (editable), what it sees rendered at its real pixels
  (`robot_reach.camera_view`) blended with the per-pixel mask of the belt the arm hides, and the scoring's coarse
  z-buffer (red dots on the belt).
- **How it works**: the algorithm in words with live counts (sampled, failed which gate, shown).
- **The scene** is editable (workspace centre and size, item height, camera position): reach and the floor follow
  at once; occlusion and the gap over the items follow after "Re-measure for this scene".
- **The use cases**: a preset per use case (the arm's own, or ready / rest), each one's best pose one click
  away, and a table of every preset's best pose side by side.
- **Compare**: any labelled pose in the table (``named:ready_to_pick``: an arm's saved positions) as a
  see-through ghost beside the best pose, scored under the same weights: its score and rank, or the gate
  it fails, and every metric next to the best's.
- **The panel**: the preset, a slider per weight, the item height and the wanted gap
  (each re-scores the whole table in ~50 ms, no re-sampling), the pose's numbers per metric (value,
  cost 0..1, weight, how much of the score it cost), its joints in degrees, the top ten and why
  candidates failed.
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from .codes import colormap_rgb
from .goals import occlusion_mask
from .ready import LABELS, METRICS, PRESETS, UNITS, PoseTable, Scores, readiness_times, score, zone_configurations

BELT = (128, 136, 148)
ITEM = (226, 150, 60)
PEDESTAL = (150, 156, 166)
HIDDEN = (214, 40, 40)
SEEN = (46, 140, 84)
FAILED = (190, 194, 200)
GHOST = (90, 160, 235)
COLORMAP = "inferno"  # Zach, 2026-12-05
SCORE = "Score"
ITEM_GRID = 4
NONE = "none"


@dataclasses.dataclass(frozen=True, eq=False)
class ReadyStudy:
    """Everything the viewer needs for one arm in one cell: what an arm's own factory returns (``file.py:func`` on the CLI).

    `presets` {use case: weights} replace ready / rest; `preset_hints` one line each; `anchors` {preset: {metric: (best, worst)}};
    `compare` the rows to offer as ghosts (default: every row whose source is labelled ``kind:name``, e.g. ``named:ready_to_pick``);
    `describe_q(q) -> str` the joints in the arm's own words (default: degrees per joint); the rest as `ReadyViewer`."""

    arm: object
    table: PoseTable
    presets: Mapping[str, Mapping[str, float]] | None = None
    preset_hints: Mapping[str, str] | None = None
    preset: str | None = None
    anchors: Mapping[str, Mapping[str, tuple[float, float]]] | None = None
    compare: Sequence[int] | None = None
    title: str | None = None
    pedestal: bool = True
    item_targets: Callable | None = None
    clearance: float = 0.05
    joint_labels: Mapping[str, str] | None = None
    describe_q: Callable[[np.ndarray], str] | None = None

    def viewer_kwargs(self) -> dict:
        return {"presets": self.presets, "preset_hints": self.preset_hints, "anchors": self.anchors, "compare": self.compare, "title": self.title,
                "pedestal": self.pedestal, "item_targets": self.item_targets, "clearance": self.clearance, "joint_labels": self.joint_labels,
                "describe_q": self.describe_q}


def labelled_rows(table: PoseTable) -> list[int]:
    """Rows whose source is a label ``kind:name`` held by that row alone (named poses, earlier solves, variants), in table order; a
    label many rows share (``refine:ready``: a local search) is a group, not a pose to compare."""
    src = [str(s) for s in table.source]
    counts: dict[str, int] = {}
    for s in src:
        counts[s] = counts.get(s, 0) + 1
    return [i for i, s in enumerate(src) if ":" in s and counts[s] == 1]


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
    def __init__(self, arm, table: PoseTable, *, preset: str | None = None, host: str = "127.0.0.1", port: int = 0, title: str | None = None,
                 pedestal: bool = True, item_targets=None, clearance: float = 0.05, anchors: dict | None = None,
                 joint_labels: dict | None = None, presets: Mapping[str, Mapping[str, float]] | None = None,
                 preset_hints: Mapping[str, str] | None = None, compare: Sequence[int] | None = None,
                 describe_q: Callable[[np.ndarray], str] | None = None, debounce_s: float = 0.2, render_camera: bool = True):
        """`pedestal`: draw a post under the arm's base (a UR on a stand); `item_targets(zone_at_item_height, grid)` ->
        (q (K, S, dof), valid (K, S)) the hovers the item labels are timed to (default: the arm's IK, tool down). `presets`: the
        arm's own use cases (default ready / rest); `compare`: rows offered as ghosts (default `labelled_rows`); `describe_q`:
        the joints in the arm's own words. `debounce_s`: how long a slider must rest before the candidates recolour and the camera
        view re-renders (0: at once, for scripts and tests)."""
        self.arm, self.table = arm, table
        self.zone, self.camera = table.zone, table.camera  # the scene as edited (the table's: as measured)
        self.pedestal = pedestal
        self.joint_labels = joint_labels or {}  # joint name -> what people call it (revolute_6 -> J2)
        self.anchors = anchors or {}  # {preset: {metric: (best, worst)}}: the arm's frozen scales per preset
        self.presets = {k: dict(v) for k, v in (presets or PRESETS).items()}
        self.preset_hints = dict(preset_hints or {})
        preset = preset if preset is not None else next(iter(self.presets))
        if preset not in self.presets:
            raise ValueError(f"preset {preset!r} is not one of {list(self.presets)}")
        self.compare_rows = list(compare) if compare is not None else labelled_rows(table)
        self.describe_q = describe_q
        self.compare_row: int | None = None
        self.item_targets = item_targets or (lambda z, grid: zone_configurations(arm, z, grid=grid))
        self.lock = threading.RLock()
        self.weights = dict(self.presets[preset])
        self._last_preset = preset
        self.item_height = self.zone.item_height
        self.clearance = clearance
        self.rank = 0
        self.scores: Scores | None = None
        self._muted = False
        self._item_ws = None  # (item height, K, S, dof, valid) cache for the item labels
        self.debounce_s = float(debounce_s)
        self._timers: dict[str, threading.Timer] = {}
        self._renderer = None
        self._render_gen = 0
        self.camera_view = None  # the last CameraView (camera_view.CameraView)
        self._view_b64: tuple[str, str] | None = None
        self.render_camera = render_camera and self.camera is not None
        self.colour_range = (0.0, 1.0)
        # WHY framed from the cell itself (zone corners, the arm's base, where passing hands sit, the camera) and not fixed numbers:
        # a UR on a stand and a five-bar hung over the belt live at very different heights
        z = self.zone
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
                               control_width="large", home_target=tuple(map(float, target)), home_distance=float(max(0.6, 1.2 * np.linalg.norm(hi - lo))),
                               home_direction=(1.0, -0.9, 0.9))
            self.viewer = Viewer(cfg)
            self.server = self.viewer.server
            self.viewer.camera.fit_home(tuple(map(float, lo)), tuple(map(float, hi)), direction=(1.0, -0.9, 0.9), margin=1.05)
        except ImportError:
            import viser

            self.viewer = None
            self.server = viser.ViserServer(host=host, port=port)
        self.url = f"http://{host}:{self.server.get_port()}/"
        self._build_scene()
        self._build_arm()
        self._build_gui()
        self.rescore()

    # ================================================================== helpers
    def _later(self, key: str, fn: Callable[[], None], delay: float | None = None):
        """Run `fn` once the calls for `key` have rested `delay` s (debounce); at once when the viewer's debounce is 0."""
        delay = self.debounce_s if delay is None else delay
        old = self._timers.pop(key, None)
        if old is not None:
            old.cancel()
        if delay <= 0:
            fn()
            return
        t = threading.Timer(delay, fn)
        t.daemon = True
        self._timers[key] = t
        t.start()

    @property
    def scene_changed(self) -> bool:
        """The edited scene is not the one the table was measured in (occlusion, clearance and readiness are the measured scene's)."""
        return self.zone != self.table.zone or self.camera != self.table.camera

    def _scored_table(self) -> PoseTable:
        # WHY replace the zone: reach and the floor are recomputed from the zone on every score; what the table measured stays
        return self.table if self.zone == self.table.zone else dataclasses.replace(self.table, zone=self.zone)

    # ================================================================== scene
    def _build_scene(self):
        self._draw_workspace()
        if self.pedestal:
            self.server.scene.add_box("/scene/pedestal", color=PEDESTAL, dimensions=(0.16, 0.16, 0.7), position=(0.0, 0.0, -0.35 - 0.001), opacity=0.8)
        self._draw_camera()
        self.h_items = []

    def _draw_workspace(self):
        s, z = self.server.scene, self.zone
        a, c = z.axes
        self.R_zone = np.column_stack([c, a, z.up])  # x across, y along, z the belt's normal
        s.add_box("/scene/belt", color=BELT, dimensions=(z.width, z.length + 0.3, 0.04), wxyz=_wxyz(self.R_zone),
                  position=tuple(map(float, np.asarray(z.centre) - 0.02 * z.up)))
        outline = z.points(0.002, grid=2)[[0, 1, 3, 2, 0]]
        segs = np.stack([outline[:-1], outline[1:]], axis=1).astype(np.float32)
        s.add_line_segments("/scene/workspace", segs, colors=(240, 240, 240), thickness=2.0, thickness_units="screen")
        self.region = z.points(0.0, grid=max(z.grid * 2, 12))

    def _draw_camera(self):
        if self.camera is None:
            return
        s, cam = self.server.scene, self.camera
        (W, H, fx, fy, cx, cy), _ = cam.pinhole()
        R = cam.frame(self.zone.centre)
        p = np.asarray(cam.position, float)
        show = bool(getattr(self, "g_frustum", None) is None or self.g_frustum.value)
        s.add_camera_frustum("/camera/frustum", fov=2 * math.atan(0.5 * H / fy), aspect=W / H, scale=0.08, thickness=0.004, color=(56, 116, 203),
                             wxyz=_wxyz(R), position=tuple(map(float, p)), visible=show)
        s.add_label("/camera/label", cam.name, position=tuple(map(float, p + [0, 0, 0.05])), visible=show)

    def _build_arm(self):
        s = self.server.scene
        self.h_mesh = []
        for i, m in enumerate(self.arm.meshes):
            if m.draw and m.faces is not None:
                h = s.add_mesh_simple(f"/arm/mesh_{i}", np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32),
                                      color=m.color or (180, 186, 196), flat_shading=False)
                self.h_mesh.append((i, h))
        self.h_tcp = s.add_frame("/arm/tcp", axes_length=0.06, axes_radius=0.004)
        self.h_ghost = []  # the compare pose: the same meshes, see-through, built on first use

    def _ghost_meshes(self):
        if not self.h_ghost:
            s = self.server.scene
            for i, m in enumerate(self.arm.meshes):
                if m.draw and m.faces is not None:
                    h = s.add_mesh_simple(f"/ghost/mesh_{i}", np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32),
                                          color=GHOST, opacity=0.35, flat_shading=False, visible=False)
                    self.h_ghost.append((i, h))
        return self.h_ghost

    # ================================================================== GUI
    def _build_gui(self):
        g = self.server.gui
        hint = " ".join(f"{k}: {v}." for k, v in self.preset_hints.items()) or "ready: near every item, clear of items and camera. rest: low holding energy first."
        self.g_preset = g.add_dropdown("Use case", (*self.presets, "custom"), initial_value=self._last_preset, hint=hint)
        self.g_preset.on_update(lambda _e: self._on_preset())
        self.g_hint = g.add_html("")
        self.g_score = g.add_html("")
        self.g_stale = g.add_html("")
        if self.compare_rows:
            names = [str(self.table.source[i]) for i in self.compare_rows]
            self.g_compare = g.add_dropdown("Compare with", (NONE, *names), initial_value=NONE,
                                            hint="a labelled pose (e.g. today's named poses) as a blue ghost, scored under the same weights")
            self.g_compare.on_update(lambda _e: self._on_compare())
            self.g_compare_html = g.add_html("")
        else:
            self.g_compare = None
        with g.add_folder("How it works", expand_by_default=True):
            self.g_how = g.add_html("")
        with g.add_folder("Every use case", expand_by_default=True):
            self.g_presets = g.add_html("")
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
        with g.add_folder("Candidates"):
            self.g_color = g.add_dropdown("Colour by", (SCORE, *[LABELS[m] for m in METRICS]), initial_value=SCORE,
                                          hint="the candidates and the heat map: the score, or one metric's cost (bright = good)")
            self.g_color.on_update(lambda _e: self._later("candidates", self._draw_candidates))
            n = max(2, len(self.table))
            self.g_range = g.add_multi_slider("Shown (rank)", min=1, max=n, step=1, initial_value=(1, min(100, n)),
                                              hint="the ranks drawn as dots at their hands (1 = the best); the colours stretch over the ranks shown")
            self.g_range.on_update(lambda _e: self._later("candidates", self._draw_candidates))
            self.g_failed = g.add_checkbox("Failed candidates", initial_value=False)
            self.g_failed.on_update(lambda _e: self._draw_candidates())
            self.g_heat = g.add_checkbox("Heat map on the belt", initial_value=True)
            self.g_heat.on_update(lambda _e: self._draw_candidates())
            self.g_legend = g.add_html("")
        with g.add_folder("Items"):
            self.g_items = g.add_checkbox("Show items", initial_value=True)
            self.g_items.on_update(lambda _e: self._draw_items())
            self.g_labels = g.add_checkbox("Label every item", initial_value=True)
            self.g_labels.on_update(lambda _e: self._draw_items())
            self.g_h = g.add_slider("Item height (mm)", min=0, max=300, step=5, initial_value=round(1e3 * self.item_height),
                                    hint="the tallest item passing: the arm must clear it")
            self.g_h.on_update(lambda _e: self._on_scene())
            self.g_gap = g.add_slider("Wanted gap (mm)", min=0, max=200, step=5, initial_value=round(1e3 * self.clearance),
                                      hint="the gap over the items at which 'clear of passing items' costs nothing")
            self.g_gap.on_update(lambda _e: self._on_scene())
        z = self.zone
        with g.add_folder("Workspace", expand_by_default=False):
            self.g_ws_centre = g.add_vector3("Centre (m)", initial_value=tuple(float(v) for v in z.centre), step=0.005,
                                             hint="the middle of the work surface, arm frame (from the description)")
            self.g_ws_size = g.add_vector2("Length × width (m)", initial_value=(float(z.length), float(z.width)), min=(0.05, 0.05), step=0.01,
                                           hint="along the belt's travel × across it")
            for h in (self.g_ws_centre, self.g_ws_size):
                h.on_update(lambda _e: self._later("workspace", self._on_workspace))
            self.g_remeasure_ws = g.add_button("Re-measure for this scene", hint="occlusion and the lowest point over the workspace, on every passing pose")
            self.g_remeasure_ws.on_click(lambda _e: self._remeasure())
        if self.camera is not None:
            with g.add_folder("Camera", expand_by_default=True):
                (W, H, fx, fy, *_), assumed = self.camera.pinhole()
                g.add_html(f"<div style='font-size:12px'><b>{html.escape(self.camera.name)}</b> · {W} × {H} px, f {fx:.0f} px"
                           + (" <span style='color:rgb(214,150,40)'>(intrinsics assumed: a D435's colour stream)</span>" if assumed else "") + "</div>")
                self.g_frustum = g.add_checkbox("Show the camera", initial_value=True)
                self.g_frustum.on_update(lambda _e: self._draw_camera())
                self.g_cam_pos = g.add_vector3("Position (m)", initial_value=tuple(float(v) for v in self.camera.position), step=0.005,
                                               hint="move the camera (its orientation is kept); re-measure to score the new view")
                self.g_cam_pos.on_update(lambda _e: self._later("camera", self._on_camera))
                self.g_view_on = g.add_checkbox("Render what it sees", initial_value=self.render_camera,
                                                hint="the arm, belt and items from the camera at its real pixels (~1-10 s per pose, in the background)")
                self.g_view_on.on_update(lambda _e: self._request_render())
                self.g_view_mix = g.add_slider("Image ↔ occlusion mask", min=0.0, max=1.0, step=0.05, initial_value=0.5,
                                               hint="0: the rendered image; 1: the per-pixel mask (red: belt the arm hides, green: belt seen)")
                self.g_view_mix.on_update(lambda _e: self._later("mix", self._show_view))
                self.g_view = g.add_html("")
                self.g_hidden = g.add_checkbox("Coarse mask on the belt", initial_value=True,
                                               hint="the scoring's z-buffer: red dots on the belt points the arm hides")
                self.g_hidden.on_update(lambda _e: self._draw_pose())
                self.g_cam = g.add_html("")
                self.g_remeasure_cam = g.add_button("Re-measure for this scene", hint="occlusion and the lowest point over the workspace, on every passing pose")
                self.g_remeasure_cam.on_click(lambda _e: self._remeasure())
        else:
            self.g_hidden = None
        with g.add_folder("Top ten", expand_by_default=False):
            self.g_top = g.add_html("")
        with g.add_folder("Why candidates failed", expand_by_default=False):
            self.g_fail = g.add_html("")
        with g.add_folder("Assumptions", expand_by_default=False):
            self.g_notes = g.add_html("")
        self._draw_notes()

    def _draw_notes(self):
        self.g_notes.content = "<small>" + "<br>".join(html.escape(n) for n in self.table.notes) + "</small>"

    # ================================================================== events
    def _on_preset(self):
        name = self.g_preset.value
        if name == "custom":
            return
        self._muted = True
        try:
            for m, h in self.g_w.items():
                h.value = float(self.presets[name].get(m, 0.0))
        finally:
            self._muted = False
        self.weights = dict(self.presets[name])
        self._last_preset = name
        self.rescore()

    def set_preset(self, name: str):
        """Script hook (tests, headless checks): pick a use case as the dropdown does."""
        self.g_preset.value = name
        self._on_preset()

    def _on_compare(self):
        v = self.g_compare.value if self.g_compare is not None else NONE
        self.compare_row = None if v == NONE else next(i for i in self.compare_rows if str(self.table.source[i]) == v)
        self._draw_compare()

    def set_compare(self, label: str | None):
        """Script hook: show the labelled row `label` as the ghost (None: hide it)."""
        if self.g_compare is not None:
            self.g_compare.value = label or NONE
            self._on_compare()

    def _on_weight(self, m: str):
        if self._muted:
            return
        self.weights = {k: float(h.value) for k, h in self.g_w.items()}
        preset = self.presets.get(self.g_preset.value)
        if preset is not None and any(abs(self.weights[k] - preset.get(k, 0.0)) > 1e-9 for k in METRICS):
            self._muted = True
            self.g_preset.value = "custom"
            self._muted = False
        self._later("rescore", self.rescore)

    def _on_scene(self):
        self.item_height = 1e-3 * float(self.g_h.value)
        self.clearance = 1e-3 * float(self.g_gap.value)
        self._later("rescore", self.rescore)

    def _on_workspace(self):
        c, (length, width) = tuple(map(float, self.g_ws_centre.value)), tuple(map(float, self.g_ws_size.value))
        self.set_scene(zone=dataclasses.replace(self.zone, centre=c, length=length, width=width))

    def _on_camera(self):
        self.set_scene(camera=dataclasses.replace(self.camera, position=tuple(map(float, self.g_cam_pos.value))))

    def set_scene(self, *, zone=None, camera=None):
        """Script hook and the Workspace / Camera folders: edit the scene; re-scores (reach, floor) and re-renders at once, the
        measured numbers (occlusion, clearance, readiness) stay the measured scene's until `remeasure`."""
        with self.lock:
            if zone is not None:
                self.zone = zone
                self._item_ws = None
                self._draw_workspace()
            if camera is not None:
                self.camera = camera
                self._draw_camera()
        self.rescore()

    def _remeasure(self):
        threading.Thread(target=self.remeasure, daemon=True).start()

    def remeasure(self):
        """Measure occlusion and the lowest point over the workspace again for the edited scene, on every passing pose."""
        from .ready import remeasure_scene

        def progress(msg):
            self.g_stale.content = f"<div style='font-size:12px;color:rgb(214,150,40)'>re-measuring: {html.escape(msg)}</div>"

        table = remeasure_scene(self.arm, self.table, zone=self.zone, camera=self.camera, progress=progress)
        with self.lock:
            self.table = table
        self._draw_notes()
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
            name = self.g_preset.value if self.g_preset.value != "custom" else self._last_preset
            self.scores = score(self._scored_table(), self.weights, item_height=self.item_height, clearance=self.clearance,
                                anchors=self.anchors.get(name))
            n = len(self.scores.order)
            self._muted = True
            self.g_rank.max = max(2, min(n, 50))
            self.g_rank.value = 1
            lo, hi = self.g_range.value
            self.g_range.max = max(2, n)
            self.g_range.value = (min(int(lo), max(1, n)), min(int(hi), max(2, n)))
            self._muted = False
            self.rank = 0
            self._draw_candidates()
            self._draw_pose()
            self._draw_tables()
            self._draw_compare()
            self._draw_presets()
            self._draw_how()
            self.g_stale.content = ("<div style='font-size:12px;color:rgb(214,150,40)'>The scene was edited: reach and the floor follow it; "
                                    "occlusion, the gap over items and readiness are still the measured scene's. Re-measure (Workspace or "
                                    "Camera folder) to score the new scene.</div>") if self.scene_changed else ""

    def _colour_values(self) -> tuple[np.ndarray, str]:
        sc = self.scores
        key = self.g_color.value
        if key == SCORE:
            return sc.total, "score"
        m = next(k for k in METRICS if LABELS[k] == key)
        return 1.0 - sc.cost[m], f"{LABELS[m].lower()} (1 − cost)"

    def shown_rows(self) -> np.ndarray:
        """The rows drawn as dots: ranks lo..hi of the passing poses (the range slider)."""
        lo, hi = (int(v) for v in self.g_range.value)
        return self.scores.order[max(0, lo - 1) : hi]

    def _draw_candidates(self):
        s, sc, t = self.server.scene, self.scores, self.table
        if sc is None:
            return
        vals, what = self._colour_values()
        hand = t.hand
        idx = self.shown_rows()
        idx = idx[np.isfinite(vals[idx]) & np.all(np.isfinite(hand[idx]), axis=1)]
        # WHY stretched to what is shown (Zach, 2026-12-05): over every pose the top hundred are one colour; over the shown ranks
        # the differences you are looking at get the whole map
        vmin, vmax = (float(vals[idx].min()), float(vals[idx].max())) if len(idx) else (0.0, 1.0)
        if vmax <= vmin:
            vmax = vmin + 1e-9
        self.colour_range = (vmin, vmax)
        if len(idx):
            order = idx[np.argsort(vals[idx], kind="stable")]  # the best drawn last (on top)
            rgb = colormap_rgb(vals[order], vmin, vmax, COLORMAP)
            s.add_point_cloud("/marks/candidates", hand[order].astype(np.float32), rgb.astype(np.uint8), point_size=0.009, point_shape="circle")
        else:
            s.add_point_cloud("/marks/candidates", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), point_size=0.01, visible=False)
        bad = ~sc.passed & np.all(np.isfinite(hand), axis=1)
        if self.g_failed.value and bad.any():
            s.add_point_cloud("/marks/failed", hand[bad].astype(np.float32), np.array(FAILED, np.uint8), point_size=0.005)
        else:
            s.add_point_cloud("/marks/failed", np.zeros((0, 3), np.float32), np.array(FAILED, np.uint8), point_size=0.005, visible=False)
        ok = sc.passed & np.isfinite(vals)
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
            total = np.nan_to_num(sc.total[ok][near], nan=-np.inf)
            best: dict[tuple[int, int], float] = {}
            top: dict[tuple[int, int], float] = {}
            for i, j, v, tt in zip(la, lc, vals[ok][near], total):
                if tt > top.get((i, j), -np.inf):
                    top[(i, j)] = float(tt)
                    best[(i, j)] = float(v)
            if best:
                keys = np.array(list(best.keys()), float).reshape(-1, 2)
                a, c = z.axes
                centres = (np.asarray(z.centre) + ((keys[:, 0] + 0.5) * cell)[:, None] * a + ((keys[:, 1] + 0.5) * cell)[:, None] * c
                           + 0.004 * z.up)
                hv = np.array(list(best.values()))
                rgb = colormap_rgb(hv, float(hv.min()), float(max(hv.max(), hv.min() + 1e-9)), COLORMAP)
                s.add_point_cloud("/marks/heat", centres.astype(np.float32), rgb.astype(np.uint8), point_size=cell * 0.95, point_shape="square")
        else:
            s.add_point_cloud("/marks/heat", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), point_size=0.04, visible=False)
        ramp = "".join(f"rgb({r},{g},{b}) {100 * k / 16:.0f}%," for k, (r, g, b) in
                       enumerate(colormap_rgb(np.linspace(0, 1, 17), 0, 1, COLORMAP)))[:-1]
        lo, hi = (int(v) for v in self.g_range.value)
        self.g_legend.content = (f"<div style='font-size:12px'>Colour: {html.escape(what)}, ranks {lo}–{hi} ({len(idx)} dots)"
                                 f"<div style='height:10px;border-radius:3px;background:linear-gradient(90deg,{ramp})'></div>"
                                 f"<div style='display:flex;justify-content:space-between'><span>{vmin:.3f}</span><span>{vmax:.3f}</span></div>"
                                 "<small>Inferno, stretched over the ranks shown (bright = better). Heat map: per 60 mm cell of the belt, the "
                                 "best-scoring pose whose hand is over it, stretched over its own cells.</small></div>")
        self._draw_how()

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
        # what the camera loses, coarse: the scoring's own z-buffer on the belt's sample points
        hidden = np.zeros(len(self.region), bool)
        if self.camera is not None:
            S = self.arm.surface(q[None], max_per_mesh=None)[0]
            S = S[np.all(np.isfinite(S), axis=1)]
            hidden = occlusion_mask(self.camera, self.region, S)
        lift = 0.012 * self.zone.up
        if self.g_hidden is not None and self.g_hidden.value:
            rgb = np.where(hidden[:, None], np.array(HIDDEN), np.array(SEEN)).astype(np.uint8)
            s.add_point_cloud("/marks/hidden", (self.region + lift).astype(np.float32), rgb, point_size=0.016, point_shape="circle")
        else:
            s.add_point_cloud("/marks/hidden", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), point_size=0.01, visible=False)
        self._camera_image(hidden)
        self._draw_items()
        self._draw_values(i)
        self._request_render()

    # ================================================================== the camera's view
    def _request_render(self):
        if self.camera is None:
            return
        if not self.g_view_on.value:
            self.g_view.content = ""
            return
        self._render_gen += 1
        gen = self._render_gen
        self.g_view.content = (self.g_view.content or "") if self._view_b64 else "<small>rendering the camera's view …</small>"
        self._later("render", lambda: threading.Thread(target=self._render, args=(gen,), daemon=True).start(), max(self.debounce_s, 0.3) if self.debounce_s > 0 else 0)

    def _render(self, gen: int):
        from .camera_view import CameraRenderer

        i = self.current()
        if i is None:
            return
        if self._renderer is None:
            self._renderer = CameraRenderer(self.arm)
        z = dataclasses.replace(self.zone, item_height=max(self.item_height, 1e-3))
        items = [] if not self.g_items.value else (
            [(p, it.size) for p, it in zip(z.item_centres(), z.items)] if z.items else
            [(p, (0.05, 0.05, max(self.item_height, 0.004))) for p in z.points(0.0, ITEM_GRID)])
        view = self._renderer.render(self.camera, self.table.q[i], z, items=items)
        if gen != self._render_gen:
            return  # a newer pose asked meanwhile
        self.camera_view = view
        self._view_b64 = (_jpeg_b64(view.rgb), _jpeg_b64(view.mask_rgb()))
        self._show_view()

    def _show_view(self):
        if self._view_b64 is None or self.camera_view is None:
            return
        a = float(self.g_view_mix.value)
        v = self.camera_view
        W, H = v.pinhole[:2]
        img, mask = self._view_b64
        self.g_view.content = (
            f"<div style='position:relative;width:100%;aspect-ratio:{W}/{H}'>"
            f"<img src='data:image/jpeg;base64,{img}' style='position:absolute;inset:0;width:100%;height:100%'>"
            f"<img src='data:image/jpeg;base64,{mask}' style='position:absolute;inset:0;width:100%;height:100%;opacity:{a:.2f}'></div>"
            f"<div style='font-size:12px'>The camera's view at its {W} × {H} px: <b style='color:rgb(214,40,40)'>{100 * v.hidden_fraction:.1f}%</b> "
            "of the belt's pixels hidden by the arm (this pose). The score's occlusion is the coarse z-buffer below (fast enough for every "
            "candidate); this is the exact picture of one pose.</div>")

    def _camera_image(self, hidden: np.ndarray):
        if self.camera is None:
            return
        n = max(self.zone.grid * 2, 12)
        grid = hidden.reshape(n, n)  # rows along the belt, columns across it
        cells = "".join(f"<div style='background:{'rgb(214,40,40)' if v else 'rgba(150,158,170,.35)'}'></div>" for v in grid.ravel())
        self.g_cam.content = (
            f"<div style='font-size:12px'>The scoring's coarse view ({self.camera.resolution_deg:g}° bins): "
            f"<b style='color:rgb(214,40,40)'>red</b> = hidden ({100 * hidden.mean():.0f}%)</div>"
            f"<div style='display:grid;grid-template-columns:repeat({n},1fr);gap:1px;width:140px;aspect-ratio:{self.zone.width / self.zone.length:.3f};"
            f"margin:4px 0'>{cells}</div><small>↕ along the belt · ↔ across it</small>")

    # ================================================================== items
    def _item_times(self, q: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Seconds from q to a tool-down hover over each item (fastest branch, slowest joint)."""
        h = round(self.item_height, 4)
        if self._item_ws is None or self._item_ws[0] != h:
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
        show = bool(self.g_items.value)
        for k, p in enumerate(pts):
            s.add_box(f"/items/box_{k}", color=ITEM, dimensions=(0.05, 0.05, h), wxyz=_wxyz(self.R_zone),
                      position=tuple(map(float, p + z.up * h / 2)), visible=show)
            text = f"{1e3 * dist[k]:.0f} mm · {times[k]:.2f} s" if np.isfinite(times[k]) else f"{1e3 * dist[k]:.0f} mm · unreachable"
            s.add_label(f"/items/label_{k}", text, position=tuple(map(float, tops[k] + 0.02 * z.up)), visible=show and bool(self.g_labels.value))
        self.item_values = {"distance_m": dist, "time_s": times}

    # ================================================================== panels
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
        joints = self._joints_text(self.table.q[i])
        p = self.table.hand[i]
        self.g_values.content = (
            "<table style='width:100%;font-size:12px;border-collapse:collapse'><tr style='opacity:.7'><td>metric</td><td style='text-align:right'>value</td>"
            "<td>cost</td><td style='text-align:right'>weight</td><td style='text-align:right'>score lost</td></tr>" + "".join(rows) + "</table>"
            f"<div style='font-size:12px;margin-top:6px'><b>Hand</b> x {1e3 * p[0]:.0f} · y {1e3 * p[1]:.0f} · z {1e3 * p[2]:.0f} mm"
            f"<br><b>Joints</b> {html.escape(joints)}</div>")

    def _draw_how(self):
        """The algorithm in words, with live counts (Zach, 2026-12-05: "explain the algorithm in the viewer itself")."""
        sc, t = self.scores, self.table
        if sc is None:
            return
        kinds: dict[str, int] = {}
        for s in t.source:
            k = str(s).partition(":")[0]
            kinds[k] = kinds.get(k, 0) + 1
        words = {"hand": "IK hand poses over the workspace", "joint": "joint samples", "refine": "local-search samples"}
        made = ", ".join(f"{n} {words.get(k, k + ' (labelled)')}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1]))
        fails = "".join(f"<li>{html.escape(k)}: {v}</li>" for k, v in sc.failures().items())
        lo, hi = (int(v) for v in self.g_range.value)
        w = {m: v for m, v in self.weights.items() if v}
        cam = (f"the coarse angular z-buffer ({self.camera.resolution_deg:g}° bins, fast enough for every candidate; the Camera folder "
               "renders the exact pixels of the one pose shown)") if self.camera is not None else "no camera: 0"
        self.g_how.content = (
            "<div style='font-size:12px;line-height:1.4'>"
            f"<b>1 · Sample</b> {len(t)} joint configurations: {html.escape(made)}. Measured once (FK, every arm point, the camera, "
            "holding torque, the time to each item), saved; nothing below re-samples."
            f"<br><b>2 · Gate</b> pass / fail before any weight. {len(sc.order)} pass, {len(t) - len(sc.order)} fail:<ul style='margin:2px 0 2px 16px;padding:0'>{fails}</ul>"
            "<b>3 · Cost</b> each metric to 0 (best) … 1 (worst):<ul style='margin:2px 0 2px 16px;padding:0'>"
            "<li>quick to every item: mean s to a hover over each item point (trapezoid per joint, slowest joint, fastest IK branch)</li>"
            "<li>near the items: mean hand distance to the item tops</li>"
            f"<li>clear of items: (wanted gap {1e3 * self.clearance:.0f} mm − gap) / wanted gap; gap = lowest arm point over the belt − {1e3 * self.item_height:.0f} mm</li>"
            f"<li>out of the camera's view: the share of the belt the arm hides, {cam}</li>"
            f"<li>low holding energy: {sc.energy_unit} to hold the pose</li><li>tool pointing down: angle from straight down / 180°</li></ul>"
            "Seconds, mm and W scale by the use case's anchors (best … worst), else min … max over the passing poses."
            f"<br><b>4 · Score</b> = 1 − Σ wᵢ·costᵢ / Σ wᵢ, weights {html.escape(', '.join(f'{k} {v:g}' for k, v in w.items()))}; "
            f"ranked; ranks {lo}–{hi} drawn.</div>")

    def _joints_text(self, q) -> str:
        if self.describe_q is not None:
            return self.describe_q(np.asarray(q, float))
        return " · ".join(f"{self.joint_labels.get(n, n.replace('_joint', ''))} {math.degrees(v):.1f}°" for n, v in zip(self.table.joint_names, q))

    def _score_preset(self, name: str) -> Scores:
        return score(self._scored_table(), self.presets[name], item_height=self.item_height, clearance=self.clearance, anchors=self.anchors.get(name))

    def _draw_compare(self):
        """The ghost at the compare row, and its numbers beside the shown pose's under the same weights."""
        hint = self.preset_hints.get(self.g_preset.value if self.g_preset.value != "custom" else self._last_preset, "")
        self.g_hint.content = f"<div style='font-size:12px;opacity:.8'>{html.escape(hint)}</div>" if hint else ""
        if self.g_compare is None:
            return
        j = self.compare_row
        if j is None:
            for _k, h in self.h_ghost:
                h.visible = False
            self.g_compare_html.content = ""
            return
        q = self.table.q[j]
        ghost = self._ghost_meshes()
        if ghost:
            T = np.asarray(self.arm.mesh_poses(q[None]), float)[0]
            with self.server.atomic():
                for k, h in ghost:
                    ok = bool(np.all(np.isfinite(T[k])))
                    h.visible = ok
                    if ok:
                        h.position = tuple(map(float, T[k, :3, 3]))
                        h.wxyz = _wxyz(T[k, :3, :3])
        sc, i = self.scores, self.current()
        rank = np.flatnonzero(sc.order == j)
        verdict = (f"score <b>{sc.total[j]:.3f}</b> · rank {int(rank[0]) + 1} of {len(sc.order)}" if len(rank) else
                   f"<b style='color:rgb(214,40,40)'>fails: {html.escape(str(sc.why[j]))}</b>")
        rc, rb = sc.row(j), (sc.row(i) if i is not None else None)
        rows = "".join(
            f"<tr><td>{html.escape(LABELS[m])}</td><td style='text-align:right'>{_fmt(m, rc[m]['value'])} {rc[m]['unit']}</td>"
            f"<td style='text-align:right;opacity:.7'>{'' if rb is None else _fmt(m, rb[m]['value']) + ' ' + rb[m]['unit']}</td></tr>" for m in METRICS)
        self.g_compare_html.content = (
            f"<div style='font-size:12px;padding-right:8px'><span style='color:rgb{GHOST}'>■</span> {html.escape(_source(str(self.table.source[j])))}: {verdict}"
            "<table style='width:100%;font-size:12px;table-layout:fixed'><col style='width:50%'><col><col><tr style='opacity:.7'><td>metric</td>"
            "<td style='text-align:right'>ghost</td><td style='text-align:right'>shown</td></tr>" + rows + "</table>"
            f"<b>Joints</b> {html.escape(self._joints_text(q))}</div>")

    def _draw_presets(self):
        """Every use case's best pose side by side (each scored with its own weights and anchors, at the current item height and gap)."""
        rows = []
        for name in self.presets:
            sc = self._score_preset(name)
            if not len(sc.order):
                rows.append(f"<tr><td>{html.escape(name)}</td><td colspan=5>no pose passes</td></tr>")
                continue
            i = int(sc.order[0])
            r = sc.row(i)
            p = self.table.hand[i]
            here = " style='font-weight:600'" if name == self.g_preset.value else ""
            rows.append(f"<tr{here}><td>{html.escape(name)}</td><td>{sc.total[i]:.3f}</td><td>{_fmt('readiness', r['readiness']['value'])} s</td>"
                        f"<td>{_fmt('clearance', r['clearance']['value'])}</td><td>{_fmt('occlusion', r['occlusion']['value'])}%</td>"
                        f"<td>{_fmt('energy', r['energy']['value'])}</td></tr>"
                        f"<tr><td colspan=6 style='opacity:.7;padding-bottom:4px'>hand {1e3 * p[0]:.0f}, {1e3 * p[1]:.0f}, {1e3 * p[2]:.0f} mm · "
                        f"{html.escape(self._joints_text(self.table.q[i]))}</td></tr>")
        self.g_presets.content = ("<table style='width:100%;font-size:11px'><tr style='opacity:.7'><td>use case</td><td>score</td><td>ready</td>"
                                  f"<td>gap mm</td><td>hidden</td><td>{self.scores.energy_unit}</td></tr>" + "".join(rows) + "</table>"
                                  "<small>Pick a use case above to see its pose.</small>")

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


def _jpeg_b64(rgb: np.ndarray, quality: int = 85) -> str:
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


# ====================================================================== CLI
def load_or_measure(spec: str = "ur5e_belt", table_path: Path | None = None, fresh: bool = False, joint_samples: int = 3000):
    """(arm, table) for an example: the saved table when its file exists (and not `fresh`), else measured and saved."""
    import time

    from .examples import READY_EXAMPLES
    from .ready import candidates, measure

    if spec not in READY_EXAMPLES:
        raise SystemExit(f"ready: {spec!r} is not an example ({', '.join(READY_EXAMPLES)}) nor file.py:func / module:func")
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


def load_study(spec: str, table_path: Path | None = None, fresh: bool = False) -> ReadyStudy:
    """A ReadyStudy from an example name (examples.READY_EXAMPLES), ``/abs/file.py:func`` or ``module:func`` (the factory returns a
    ReadyStudy or an (arm, table) pair; it owns its own table cache)."""
    if ":" not in spec:
        arm, table = load_or_measure(spec, table_path, fresh)
        return ReadyStudy(arm=arm, table=table)
    from .__main__ import _load_spec

    out = _load_spec(spec)()
    return out if isinstance(out, ReadyStudy) else ReadyStudy(arm=out[0], table=out[1])


def print_presets(st: ReadyStudy) -> None:
    from .ready import pick

    presets = st.presets or PRESETS
    for name, w in presets.items():
        sc = score(st.table, w, clearance=st.clearance, anchors=(st.anchors or {}).get(name))
        p = pick(st.table, sc)
        if p is None:
            print(f"{name}: no candidate passes")
            continue
        vals = ", ".join(f"{m} {_fmt(m, v['value'])} {v['unit']}" for m, v in p.values.items())
        joints = st.describe_q(p.q) if st.describe_q is not None else str(p.joint_deg())
        print(f"{name}: score {p.score:.3f} · {joints} · {vals}", flush=True)


def cli(argv=None, *, study: Callable[[], ReadyStudy] | None = None) -> int:
    """`study`: an arm's own factory (its launcher passes it); otherwise the spec names one."""
    ap = argparse.ArgumentParser(prog="robot_reach ready", description="Ready / rest pose explorer")
    ap.add_argument("spec", nargs="?", default="ur5e_belt", help="an example, /abs/file.py:func or module:func (a ReadyStudy factory)")
    ap.add_argument("--preset", default=None, help="the use case to open on (default: the study's first)")
    ap.add_argument("--table", type=Path, help="the measured candidates (.ready.npz); measured and saved here when missing (examples)")
    ap.add_argument("--fresh", action="store_true", help="re-measure even when the table exists (examples)")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-view", action="store_true", help="print the best pose per preset and exit")
    a = ap.parse_args(argv)
    st = study() if study is not None else load_study(a.spec, a.table, a.fresh)
    print_presets(st)
    if a.no_view:
        return 0
    viewer = ReadyViewer(st.arm, st.table, preset=a.preset or st.preset, host=a.host, port=a.port, **st.viewer_kwargs())
    print(f"READY {viewer.url}", flush=True)
    threading.Event().wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
