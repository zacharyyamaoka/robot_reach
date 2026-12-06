"""Reach comparison viewer (viser): N finished analyses in one scene. `robot_reach.compare` does the maths; this draws it.

    uv run --project /home/bam/robot_reach --extra viz python -m robot_reach compare out/ur3e out/ur5e out/ur10e
    reach.compare([res_a, res_b]).display()

A SEPARATE viewer from `viewer.py` (Zach, 2026-12-06: "The current viewer is all about a single reach analysis and
configuring it. When we compare, we're no longer doing the analysis — the input is finished analyses."). Nothing here
computes reach: the inputs are saved results.

What it shows (the accepted recommendation, reports/reach-compare-proposals-2026-12-06.html):

- **Every robot at its normal base location** (base at the origin unless `--pose` says otherwise), drawn at its home
  posture in its own colour, with a transform gizmo on its base (and x, y, z / roll, pitch, yaw fields that mirror it).
- **One Workspace selector** (reachable / top-down / hemisphere / dexterous) that switches ALL robots in lock step.
- **Shells**: per robot a see-through surface traced around its voxels at that level (`compare.voxel_surface`, never a
  convex hull), parented to its base so a drag moves it with no recompute. Smaller robots draw more opaque, so a
  shell nested inside a bigger one still reads.
- **Section plane**: a world plane across x, y or z; *Cutaway* hides every shell's far side so the nested shells show,
  *Outlines* draws each robot's outline on the plane (the 3-D version of the 2-D atlas).
- **Work box**: a draggable box (gizmo + centre / size fields), and a robots x levels table of the % of the box each
  robot covers from where its base is now (the placement view's judgement, N times).
- **Different grids**: a coarser robot is snapped to its nearest voxel; the panel states each robot's voxel and the
  measured snap error.

House style (viser-3d-viewer): loopback, panel docked right, READY line.
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import numpy as np

from .compare import AXES, LEVEL_LABELS, LEVEL_MEANINGS, LEVELS, Comparison, compare
from .sampling import Box
from .viewer import _wxyz, matrix_rpy, mesh_role, wxyz_matrix

SECTION_AXES = ("off", "x", "y", "z")
BOX_EDGE = (60, 64, 72)
PLANE_RGB = (150, 156, 166)
SMOOTH = 3  # Taubin passes on the drawn shells (display only; every number comes from the voxels)


def _swatch(rgb) -> str:
    r, g, b = rgb
    return (f'<span style="display:inline-block;width:0.8em;height:0.8em;border-radius:2px;vertical-align:-0.1em;'
            f'background:rgb({r},{g},{b})"></span>')


def default_box(cmp: Comparison) -> Box:
    """A belt-like box in front of the bases: 0.6 x 0.4 x 0.2 m scaled to the smallest robot's reach."""
    r = max(min(v.reach_radius for v in cmp.robots.values()), 0.2)
    snap = lambda v: max(0.05, round(v / 0.05) * 0.05)
    size = (snap(0.75 * r), snap(0.5 * r), snap(0.25 * r))
    return Box(center=(snap(0.55 * r), 0.0, size[2] / 2), size=size)


class CompareViewer:
    def __init__(self, comparison: Comparison, *, host: str = "127.0.0.1", port: int = 0, box: Box | None = None,
                 box_step: float = 0.025, title: str | None = None):
        self.cmp = comparison
        self.box = box or default_box(comparison)
        self.box_step = float(box_step)
        self.lock = threading.RLock()
        self._muted = False
        self._dirty = threading.Event()
        self._stop = threading.Event()
        self._shell_cache: dict = {}
        lo, hi = comparison.bounds(pad=0.0)
        centre = (lo + hi) / 2
        try:
            from viser_3d_viewer import Viewer, ViewerConfig

            cfg = ViewerConfig(host=host, port=port, title=title or ("Reach compare · " + " / ".join(comparison.names)),
                               grid_size=max(4.0, float(np.ceil(np.max(hi - lo) * 1.4))), dark_mode="auto",
                               control_width="large", home_target=tuple(map(float, centre)),
                               home_distance=float(1.6 * np.max(hi - lo)), home_direction=(0.75, 1.9, 0.9))
            self.viewer = Viewer(cfg)
            self.server = self.viewer.server
            # WHY from +y: the default cutaway hides y > 0, so that is the side you look into the shells from
            self.viewer.camera.fit_home(tuple(map(float, lo)), tuple(map(float, hi)), direction=(0.75, 1.9, 0.9), margin=1.0)
        except ImportError:  # plain viser still works, without the house chrome
            import viser

            self.viewer = None
            self.server = viser.ViserServer(host=host, port=port)
        self.url = f"http://{host}:{self.server.get_port()}/"
        self._build_gui()
        self._build_scene()
        self.redraw()
        self._worker = threading.Thread(target=self._settle_loop, daemon=True)
        self._worker.start()

    # ================================================================== GUI
    def _build_gui(self):
        g, cmp = self.server.gui, self.cmp
        g.add_markdown(f"**Reach compare** — {len(cmp.names)} finished analyses in one world. Nothing is recomputed: "
                       "every voxel is an IK answer the analysis already checked.", order=0)
        self.g_level = g.add_dropdown("Workspace", LEVELS, initial_value=cmp.level, order=1,
                                      hint="One level for every robot (lock step). Judged against the world's straight down.")
        self.g_level_md = g.add_markdown("", order=2)
        self.g_level.on_update(lambda _e: self._level_changed())
        self.g_table = g.add_markdown("", order=3)

        with g.add_folder("Robots", order=10):
            self.g_show, self.g_xyz, self.g_rpy = {}, {}, {}
            for n in cmp.names:
                self.g_show[n] = g.add_checkbox(f"Show {n}", initial_value=True)
                p = cmp.poses[n]
                self.g_xyz[n] = g.add_vector3(f"{n} base x, y, z (mm)", tuple(round(float(v) * 1000, 1) for v in p[:3]), step=5.0)
                self.g_rpy[n] = g.add_vector3(f"{n} base roll, pitch, yaw (°)", tuple(round(float(v), 2) for v in np.degrees(p[3:6])),
                                              step=1.0)
                self.g_show[n].on_update(lambda _e: self.redraw())
                self.g_xyz[n].on_update(lambda _e, n=n: self._fields_changed(n))
                self.g_rpy[n].on_update(lambda _e, n=n: self._fields_changed(n))
            self.g_gizmos = g.add_checkbox("Base gizmos", initial_value=True, hint="Drag a robot's base in the scene")
            self.g_gizmos.on_update(lambda _e: self._gizmos_visible())
            self.g_reset = g.add_button("Every base back to the origin")
            self.g_reset.on_click(lambda _e: self.reset_poses())

        with g.add_folder("Section plane", order=20):
            self.g_axis = g.add_dropdown("Section across", SECTION_AXES, initial_value="y",
                                         hint="A world plane perpendicular to this axis")
            lo, hi = self.cmp.bounds()
            span = float(np.max(np.abs(np.concatenate([lo, hi]))))
            self.g_offset = g.add_slider("Plane at (m)", -round(span, 2), round(span, 2), 0.025, 0.0)
            self.g_cut = g.add_checkbox("Cutaway (hide the far side)", initial_value=True,
                                        hint="Drop every shell's faces beyond the plane, so the nested shells show")
            self.g_outline = g.add_checkbox("Outlines on the plane", initial_value=False,
                                            hint="Each robot's outline where the plane cuts its level, in its colour")
            for h in (self.g_axis, self.g_offset, self.g_cut, self.g_outline):
                h.on_update(lambda _e: self.redraw())

        with g.add_folder("Work box", order=30):
            self.g_box = g.add_checkbox("Work box", initial_value=True, hint="Coverage of this box per robot and level")
            self.g_box_c = g.add_vector3("Box centre x, y, z (mm)", tuple(round(float(v) * 1000, 1) for v in self.box.center),
                                         step=10.0)
            self.g_box_s = g.add_vector3("Box size x, y, z (mm)", tuple(round(float(v) * 1000, 1) for v in self.box.size), step=10.0,
                                         min=(10.0, 10.0, 0.0))
            self.g_box_step = g.add_slider("Box sample step (mm)", 10, 200, 5, round(self.box_step * 1000),
                                           hint="Spacing of the box's sample points: coverage = covered points / all points")
            self.g_box_only = g.add_checkbox("Shells only in the box", initial_value=False,
                                             hint="Clip every shell to the box (grown one voxel): where each robot's level "
                                                  "boundary crosses the box, as the placement view focuses on its box")
            self.g_frame_box = g.add_button("Frame the box", hint="Point the camera at the box and clip the shells to it (cutaway off: the clip is the cut)")
            self.g_box_only.on_update(lambda _e: self.redraw())
            self.g_box.on_update(lambda _e: self._box_fields_changed())
            self.g_box_c.on_update(lambda _e: self._box_fields_changed())
            self.g_box_s.on_update(lambda _e: self._box_fields_changed())
            self.g_box_step.on_update(lambda _e: self._box_fields_changed())
            self.g_frame_box.on_click(lambda _e: self.frame_box())

        with g.add_folder("Grids and limits", order=40, expand_by_default=False):
            self.g_grids = g.add_markdown("")

        with g.add_folder("What the levels mean", order=50, expand_by_default=False):
            g.add_markdown("\n".join(f"- **{LEVEL_LABELS[lv]}**: {LEVEL_MEANINGS[lv]}." for lv in LEVELS)
                           + "\n\nNested: each includes the next. Top-down and hemisphere need a sampled approach within 2° of "
                             "the world's down in a tilted base; otherwise they are judged as dexterous there (the strictest "
                             "claim the map can back).\n\n**Volume**: the level's voxels x voxel³, on each robot's own grid. "
                             "**Box**: the share of the box's sample points in a voxel of that level, from the base pose now. "
                             "**Shells** are traced around the voxels (never a convex hull, which spans the hole around "
                             "the first joint's axis) and lightly smoothed for display; the numbers come from the voxels.")

    # ================================================================== scene
    def _build_scene(self):
        s, cmp = self.server.scene, self.cmp
        self.controls = {}
        gizmo_scale = 0.25 * max(min(r.reach_radius for r in cmp.robots.values()), 0.2) + 0.05
        for k, n in enumerate(cmp.names):
            T = cmp.base_matrix(n)
            c = s.add_transform_controls(f"/robots/{n}", scale=gizmo_scale, position=tuple(T[:3, 3]), wxyz=tuple(_wxyz(T[:3, :3])),
                                         depth_test=False, line_width=2.0)
            c.on_update(lambda _e, n=n: self._gizmo_moved(n))
            self.controls[n] = c
            # labels stacked under the base, so robots sharing the origin do not hide each other's name
            s.add_label(f"/robots/{n}/label", n, position=(0.0, 0.0, -0.06 - 0.07 * k))
            self._draw_arm(n)
        self.box_control = s.add_transform_controls("/box", scale=0.18, position=tuple(self.box.center), disable_rotations=True,
                                                    depth_test=False, line_width=2.0)
        self.box_control.on_update(lambda _e: self._box_dragged())

    def _draw_arm(self, n: str):
        """The robot at its home posture, in its base frame (child of its gizmo): its meshes if it has any, else its
        skeleton in the robot's colour."""
        res = self.cmp.results.get(n)
        arm = getattr(res, "arm", None)
        s = self.server.scene
        if arm is None:
            s.add_icosphere(f"/robots/{n}/base", radius=0.03, color=self.cmp.label_rgb(n))
            return
        q = np.asarray(arm.meta.get("home", np.zeros(arm.dof)), float)
        meshes = [(i, m) for i, m in enumerate(arm.meshes or ()) if m.faces is not None and mesh_role(m) in ("visual", "both")]
        if meshes:
            T = np.asarray(arm.mesh_poses(q[None]), float)[0]
            for i, m in meshes:
                if not np.all(np.isfinite(T[i])):
                    continue
                s.add_mesh_simple(f"/robots/{n}/arm/{i}", np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32),
                                  color=tuple(int(c) for c in (m.color or (200, 203, 208))), side="double",
                                  position=tuple(T[i, :3, 3]), wxyz=tuple(_wxyz(T[i, :3, :3])))
            return
        chain = np.asarray(arm.chain(q[None]), float)[0]
        segs = np.stack([chain[:-1], chain[1:]], axis=1)
        segs = segs[np.all(np.isfinite(segs.reshape(len(segs), -1)), axis=1)]
        s.add_line_segments(f"/robots/{n}/arm", segs.astype(np.float32), np.array(self.cmp.label_rgb(n), np.uint8),
                            thickness=6.0, thickness_units="screen")
        s.add_point_cloud(f"/robots/{n}/joints", chain[np.all(np.isfinite(chain), axis=1)].astype(np.float32),
                          np.array((60, 64, 72), np.uint8), point_size=0.025, point_shape="circle")

    # ================================================================== state changes
    def _level_changed(self):
        self.cmp.set_level(self.g_level.value)
        self.redraw()

    def set_level(self, level: str):
        """Scripted lock-step switch (same as the dropdown)."""
        self.g_level.value = level  # fires _level_changed

    def _gizmo_moved(self, n: str):
        if self._muted:
            return
        c = self.controls[n]
        R = wxyz_matrix(c.wxyz)
        rpy = np.radians(matrix_rpy(R))
        self.cmp.set_pose(n, (*np.asarray(c.position, float), *rpy))
        self._muted = True
        try:
            self.g_xyz[n].value = tuple(round(float(v) * 1000, 1) for v in c.position)
            self.g_rpy[n].value = tuple(round(float(v), 2) for v in np.degrees(rpy))
        finally:
            self._muted = False
        self._dirty.set()  # WHY deferred: on_update fires every drag tick; the cut, outlines and table settle after it

    def _fields_changed(self, n: str):
        if self._muted:
            return
        self.set_pose(n, (*(np.asarray(self.g_xyz[n].value, float) / 1000), *np.radians(self.g_rpy[n].value)), fields=False)

    def set_pose(self, n: str, pose, fields: bool = True):
        """Move a robot's base (x, y, z m, roll, pitch, yaw rad): the gizmo, the fields and every derived drawing."""
        self.cmp.set_pose(n, pose)
        T = self.cmp.base_matrix(n)
        self._muted = True
        try:
            self.controls[n].position = tuple(float(v) for v in T[:3, 3])
            self.controls[n].wxyz = tuple(float(v) for v in _wxyz(T[:3, :3]))
            if fields:
                p = self.cmp.poses[n]
                self.g_xyz[n].value = tuple(round(float(v) * 1000, 1) for v in p[:3])
                self.g_rpy[n].value = tuple(round(float(v), 2) for v in np.degrees(p[3:6]))
        finally:
            self._muted = False
        self.redraw()

    def reset_poses(self):
        for n in self.cmp.names:
            self.set_pose(n, np.zeros(6))

    def _gizmos_visible(self):
        for c in self.controls.values():
            c.visible = bool(self.g_gizmos.value)

    def _box_dragged(self):
        if self._muted:
            return
        self.box = Box(center=tuple(float(v) for v in self.box_control.position), size=self.box.size)
        self._muted = True
        try:
            self.g_box_c.value = tuple(round(float(v) * 1000, 1) for v in self.box.center)
        finally:
            self._muted = False
        self._dirty.set()

    def _box_fields_changed(self):
        if self._muted:
            return
        self.set_box(Box(center=tuple(float(v) / 1000 for v in self.g_box_c.value),
                         size=tuple(max(float(v), 0.0) / 1000 for v in self.g_box_s.value)), fields=False)

    def set_box(self, box: Box, fields: bool = True):
        self.box = box
        self.box_step = float(self.g_box_step.value) / 1000
        self._muted = True
        try:
            self.box_control.position = tuple(float(v) for v in box.center)
            if fields:
                self.g_box_c.value = tuple(round(float(v) * 1000, 1) for v in box.center)
                self.g_box_s.value = tuple(round(float(v) * 1000, 1) for v in box.size)
        finally:
            self._muted = False
        self.redraw()

    def frame_box(self):
        """Point every connected camera at the box (the placement view's focus)."""
        if not self.g_box_only.value:
            self.g_box_only.value = True  # fires redraw: the shells clipped to the box
        if self.g_cut.value:
            self.g_cut.value = False  # the clip to the box already opens the shells
        c, h = np.asarray(self.box.center, float), np.asarray(self.box.size, float) / 2
        lo, hi = c - h - 0.15, c + h + 0.15
        # WHY from +y and above: the same side the default cutaway opens, so the scene reads the same after the switch
        direction = (0.5, 1.0, 1.1)
        if self.viewer is not None:
            self.viewer.camera.fit(tuple(map(float, lo)), tuple(map(float, hi)), direction=direction, margin=1.0)
            return
        d = float(np.max(hi - lo)) * 1.6
        for client in self.server.get_clients().values():
            with client.atomic():  # WHY position before look_at: viser's position setter drags look_at along
                client.camera.position = tuple(c + d * np.asarray(direction) / np.linalg.norm(direction))
                client.camera.look_at = tuple(c)

    def _settle_loop(self):
        while not self._stop.is_set():
            if self._dirty.wait(0.2):
                time.sleep(0.15)  # let a drag finish its burst of updates
                self._dirty.clear()
                try:
                    self.redraw()
                except Exception as exc:  # a drawing error must not kill the loop
                    print(f"compare viewer: redraw failed: {exc!r}", flush=True)

    # ================================================================== drawing
    def _plane(self) -> tuple[int, float] | None:
        if self.g_axis.value == "off":
            return None
        return AXES.index(self.g_axis.value), float(self.g_offset.value)

    def _shell(self, n: str) -> tuple[np.ndarray, np.ndarray]:
        appr = tuple(np.round(self.cmp.approach_base(n), 9))
        key = (n, self.cmp.level, appr)
        if key not in self._shell_cache:
            self._shell_cache[key] = self.cmp.shell(n, smooth=SMOOTH)
        return self._shell_cache[key]

    def redraw(self):
        with self.lock:
            cmp, s = self.cmp, self.server.scene
            plane = self._plane()
            vols = cmp.volumes("reachable")
            order = sorted(cmp.names, key=lambda m: vols[m])  # smallest first
            for n in cmp.names:
                self._remove(f"/robots/{n}/shell")
                if not self.g_show[n].value:
                    continue
                verts, faces = self._shell(n)
                T = cmp.base_matrix(n)
                world_c = verts[faces].mean(axis=1) @ T[:3, :3].T + T[:3, 3] if len(faces) else np.zeros((0, 3))
                keep = np.ones(len(faces), bool)
                if plane is not None and self.g_cut.value:
                    a, off = plane
                    keep &= world_c[:, a] <= off
                if self.g_box.value and self.g_box_only.value:
                    grow = cmp.robots[n].step
                    keep &= np.all(np.abs(world_c - np.asarray(self.box.center)) <= np.asarray(self.box.size) / 2 + grow, axis=1)
                faces = faces[keep]
                if not len(faces):
                    continue
                rank = order.index(n)
                # WHY smaller = more opaque: the inner shells are seen through the outer ones; fainter with outlines on
                alpha = 0.15 if (plane is not None and self.g_outline.value) else (0.8, 0.5, 0.32, 0.25)[min(rank, 3)]
                s.add_mesh_simple(f"/robots/{n}/shell", verts.astype(np.float32), faces.astype(np.uint32), color=cmp.label_rgb(n),
                                  opacity=alpha, side="double", flat_shading=False)
            self._draw_section(plane)
            self._draw_box()
            self._numbers()

    def _draw_section(self, plane):
        self._remove("/section")
        self.section = None
        if plane is None:
            return
        a, off = plane
        cmp = self.cmp
        lo, hi = cmp.bounds()
        ua, va = [k for k in range(3) if k != a]
        quad = np.zeros((4, 3))
        quad[:, a] = off
        quad[:, ua] = (lo[ua], hi[ua], hi[ua], lo[ua])
        quad[:, va] = (lo[va], lo[va], hi[va], hi[va])
        edges = np.stack([quad, np.roll(quad, -1, axis=0)], axis=1)
        self.server.scene.add_line_segments("/section/frame", edges.astype(np.float32), np.array(PLANE_RGB, np.uint8),
                                            thickness=1.5, thickness_units="screen")
        if not self.g_outline.value:
            return
        self.section = cmp.section(AXES[a], off)
        for n in cmp.names:
            seg = self.section["outlines"][n]
            if not self.g_show[n].value or not len(seg):
                continue
            self.server.scene.add_line_segments(f"/section/{n}", seg.astype(np.float32), np.array(cmp.label_rgb(n), np.uint8),
                                                thickness=3.5, thickness_units="screen")

    def _draw_box(self):
        on = bool(self.g_box.value)
        self.box_control.visible = on
        self._remove("/box/edges")
        self.coverage = None
        if not on:
            return
        h = np.asarray(self.box.size, float) / 2
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * h
        pairs = [(i, j) for i in range(8) for j in range(i + 1, 8) if (i ^ j).bit_count() == 1]
        edges = np.stack([np.stack([corners[i], corners[j]]) for i, j in pairs])  # relative to the box gizmo
        self.server.scene.add_line_segments("/box/edges", edges.astype(np.float32), np.array(BOX_EDGE, np.uint8), thickness=2.0,
                                            thickness_units="screen")
        self.coverage = self.cmp.box_coverage(self.box, self.box_step)

    def _numbers(self):
        cmp = self.cmp
        lv = cmp.level
        self.g_level_md.content = f"*{LEVEL_LABELS[lv]}*: {LEVEL_MEANINGS[lv]}."
        vol = {level: cmp.volumes(level) for level in LEVELS}
        head = " | ".join(f"**{LEVEL_LABELS[x]}**" if x == lv else LEVEL_LABELS[x] for x in LEVELS)
        rows = []
        for n in cmp.names:
            cells = " | ".join((f"**{vol[x][n]:.2f}**" if x == lv else f"{vol[x][n]:.2f}") for x in LEVELS)
            rows.append(f"| {_swatch(cmp.label_rgb(n))} {n} | {cells} |")
        md = f"**Volume (m³)**\n\n| robot | {head} |\n|---|{'---|' * len(LEVELS)}\n" + "\n".join(rows)
        if self.coverage is not None:
            cv = self.coverage
            b = self.box
            rows = []
            for n in cmp.names:
                cells = " | ".join((f"**{cv[n][x] * 100:.0f} %**" if x == lv else f"{cv[n][x] * 100:.0f} %") for x in LEVELS)
                rows.append(f"| {_swatch(cmp.label_rgb(n))} {n} | {cells} |")
            md += (f"\n\n**Box covered** ({b.size[0]:.2f} × {b.size[1]:.2f} × {b.size[2]:.2f} m at "
                   f"{', '.join(f'{v:+.2f}' for v in b.center)}; {cv.n_points:,} points every {cv.step * 1000:.0f} mm), "
                   f"from each base as it is now\n\n| robot | {head} |\n|---|{'---|' * len(LEVELS)}\n" + "\n".join(rows))
        errs = cmp.approach_errors()
        warn = [n for n in cmp.names if lv in ("top_down", "hemisphere") and errs[n] > cmp.robots[n].approach_tol_deg]
        if warn:
            md += ("\n\n⚠ " + ", ".join(warn) + f": no sampled approach within 2° of the world's down in its tilted base, so "
                   f"{LEVEL_LABELS[lv]} is judged as dexterous there.")
        steps = {n: cmp.robots[n].step for n in cmp.names}
        snap = cmp.edge_error()  # the shared world lattice (outlines, atlas): the robots-vs-robots fairness number
        sec = self.section["edge_error"] if self.section is not None else None
        if len({round(v, 6) for v in steps.values()}) > 1 or max(snap.values()) > 1e-6:
            worst = max(snap, key=snap.get)
            why = ("different voxel sizes" if len({round(v, 6) for v in steps.values()}) > 1
                   else "the same voxel, but the grids are not in phase")
            md += (f"\n\n⚠ Grids not aligned ({why}): section outlines snap to each robot's nearest voxel, edges within "
                   f"**±{snap[worst] * 1000:.0f} mm** ({worst}). Volumes and shells are exact to each robot's own grid. "
                   "*Grids and limits* has the per-robot numbers.")
        self.g_table.content = md
        lines = ["| robot | voxel | edge error | base x, y, z (m) |", "|---|---|---|---|"]
        for n in cmp.names:
            p = cmp.poses[n]
            lines.append(f"| {n} | {steps[n] * 1000:.0f} mm | ±{snap[n] * 1000:.1f} mm"
                         + (f" (plane ±{sec[n] * 1000:.1f})" if sec is not None else "")
                         + f" | {', '.join(f'{v:+.2f}' for v in p[:3])} |")
        self.g_grids.content = (
            "\n".join(lines) + f"\n\n**Edge error**: the worst distance between a point of the shared world lattice (every "
            f"{cmp.step * 1000:.0f} mm, phased on {min(cmp.names, key=lambda m: cmp.robots[m].step)}'s grid) and the voxel centre "
            "of each robot it is judged by; *plane*: the same for the section plane's points. 0 = exact; up to half a voxel "
            "when robots are on different grids or a base sits off the lattice's phase. Volumes are counted on each robot's own "
            "grid and shells are drawn in its own frame (exact to it). Box coverage, as in the placement view, looks up each "
            "box sample point's nearest voxel: it is as fine as each robot's map.")

    def _remove(self, name: str):
        try:
            self.server.scene.remove_by_name(name)
        except Exception:
            pass

    def run(self):
        print(f"READY {self.url}", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self):
        self._stop.set()
        self.server.stop()


def _parse_pose(spec: str) -> tuple[str, np.ndarray]:
    """``name=x,y,z[,roll,pitch,yaw]`` (m, deg) -> (name, (6,) m / rad)."""
    name, vals = spec.split("=", 1)
    v = [float(x) for x in vals.split(",")] + [0.0] * 6
    return name, np.array([*v[:3], *np.radians(v[3:6])], float)


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="robot_reach compare", description="Compare finished reach analyses in one scene")
    ap.add_argument("folders", nargs="+", type=Path, help="saved reach results (robot_reach.load); named by folder")
    ap.add_argument("--pose", action="append", default=[], help="name=x,y,z[,roll,pitch,yaw] (m, deg): a base pose")
    ap.add_argument("--level", choices=LEVELS, default="reachable")
    ap.add_argument("--box", help="size x,y,z in m (default: scaled to the smallest robot)")
    ap.add_argument("--centre", help="box centre x,y,z in m")
    ap.add_argument("--box-step", type=float, default=0.025, help="box sample step, m")
    ap.add_argument("--section", choices=SECTION_AXES, default=None, help="section plane axis (default y)")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-view", action="store_true", help="print volumes and box coverage, exit")
    a = ap.parse_args(argv)
    cmp = compare(list(a.folders), poses=dict(_parse_pose(p) for p in a.pose), level=a.level)
    box = default_box(cmp)
    if a.box:
        box = Box(center=box.center, size=tuple(float(v) for v in a.box.split(",")))
    if a.centre:
        box = Box(center=tuple(float(v) for v in a.centre.split(",")), size=box.size)
    if a.no_view:
        cov = cmp.box_coverage(box, a.box_step)
        edge = cmp.edge_error()
        mm = lambda v: ", ".join(f"{x * 1000:.0f}" for x in v)  # noqa: E731
        print(f"box {mm(box.size)} mm at {mm(box.center)} mm, {cov.n_points} points every {a.box_step * 1000:.0f} mm; "
              f"level: volume m^3 / box %")
        for n in cmp.names:
            cells = "  ".join(f"{lv} {cmp.volumes(lv)[n]:.3f} / {cov[n][lv] * 100:.1f} %" for lv in LEVELS)
            print(f"  {n:12s} voxel {cmp.robots[n].step * 1000:.0f} mm, edge ±{edge[n] * 1000:.1f} mm  {cells}")
        return 0
    viewer = CompareViewer(cmp, host=a.host, port=a.port, box=box, box_step=a.box_step)
    if a.section is not None:
        viewer.g_axis.value = a.section
    viewer.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
