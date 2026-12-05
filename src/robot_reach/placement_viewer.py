"""Robot placement (viser): where to put the arm's base so it covers the most of a box. `robot_reach.placement`
does the maths; this draws it.

    uv run --project /home/bam/robot_reach --extra viz --with pycollada python -m robot_reach placement out/ur5e_urdf

What it shows (Zach, 2026-12-05):

- **The box** (the workspace): width / length / height and its centre, editable; a faint outline.
- **The real arm**: the result's own meshes (URDF visual meshes; the skeleton only for an arm without any),
  posed at the base pose, reaching the covered point nearest the box's centre with a checked IK solution.
- **The base pose**: per param a slider, a "search" toggle (free) and its bounds. **Optimise** fills the free
  params with the best pose (coverage first, then the secondary you pick) and lists the distinct options it
  found, best first: click one to apply it.
- **Workspace kind**: reachable / top down / hemisphere / dexterous, judged against the world's down.
- **Arm clear of the belt plane** (default on; 2026-12-05, after Optimise drew bam_fb_v2's body through the
  belt): the box's floor plane, extended, drawn faintly; a box point counts only if the arm reaches it with its
  body (everything but the tool) at least *Clearance* above that plane. Coverage, the options, the red dots and
  the drawn arm all use it; the status line gives the drawn body's lowest point against the plane.
- **Slices**: a plane through the box (its width, length or height axis), one layer of the box's sample points
  at a time (◀ ▶ step through them). On it, the NORMAL reach map, coloured by workspace level as in the reach
  viewer, and a red dot on every box point of that layer the arm does NOT cover. Covered points get no dot.
  **All slices** shows every uncovered box point in 3-D.
  WHY (Zach: "I don't like how you show the interaction as separate line of points ... I think you could
  have drawn the slice, and then kept the normal reach map and any missing space just put red dots there").

House style (viser-3d-viewer): loopback, panel docked right, READY line.
"""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

import numpy as np

from .codes import LEVEL_NAMES, level_colors, swatch_html
from .placement import (
    KIND_LABELS,
    KIND_MEANINGS,
    KINDS,
    PARAMS,
    SECONDARY,
    WORLD_DOWN,
    Param,
    ReachGrid,
    Search,
    WorkBox,
    arm_posture,
    body_lowest_z,
    covered_mask,
    default_params,
    optimise,
    place,
    pose_matrix,
)
from .viewer import COLLISION_MESH_RGB, _wxyz, mesh_opacity, mesh_role, model_styles

GAP = (214, 40, 40)
BELT = (90, 140, 200)
BOX_EDGE = (120, 128, 140)
SLICE_EDGE = (30, 30, 36)
ARM_POSES = ("reaching the box centre", "home", "hidden")
SLICE_AXES = ("none", "width (x)", "length (y)", "height (z)")
UNITS = {"x": "mm", "y": "mm", "z": "mm", "roll": "°", "pitch": "°", "yaw": "°"}
MAX_TILES = 90  # per side of a slice raster
MAX_OPTIONS = 6


def _to_ui(name: str, v: float) -> float:
    return float(np.degrees(v)) if name in ("roll", "pitch", "yaw") else float(v) * 1000.0


def _from_ui(name: str, v: float) -> float:
    return float(np.radians(v)) if name in ("roll", "pitch", "yaw") else float(v) / 1000.0


def default_box(grid: ReachGrid) -> WorkBox:
    """A box a fair fraction of the arm's reach, standing on the world's floor (z = 0), 5 cm steps."""
    r = max(grid.reach_radius, 0.2)
    snap = lambda v: max(0.05, round(v / 0.05) * 0.05)
    h = snap(0.15 * r)
    return WorkBox(size=(snap(0.5 * r), snap(0.35 * r), h), center=(0.0, 0.0, h / 2))


class PlacementViewer:
    def __init__(self, result, *, host: str = "127.0.0.1", port: int = 0, box: WorkBox | None = None, step: float = 0.05,
                 optimise_on_start: bool = True, title: str | None = None):
        self.result = result
        self.grid = ReachGrid.from_result(result)
        self.arm = result.arm
        self.box = box or default_box(self.grid)
        self.step = float(step)
        self.params = default_params(self.grid, self.box)
        self.pose = np.array([p.value for p in (self.params[n] for n in PARAMS)], float)
        # start beside the box at its floor height, not at the bounds' middle
        self.pose[0] = self.box.center[0] - self.box.size[0] / 2 - 0.25 * self.grid.reach_radius
        self.pose[2] = self.box.center[2] - self.box.size[2] / 2
        self.search: Search | None = None
        self.lock = threading.RLock()
        self._muted = False
        self.mesh_handles: list = []
        self._option_buttons: list = []
        r = self.grid.reach_radius
        c, hs = np.asarray(self.box.center, float), np.asarray(self.box.size, float) / 2
        # WHY framed tight: the box and the arm around it, not the whole reach sphere (the first framing left both tiny)
        lo, hi = c - hs - 0.55 * r, c + hs + np.array([0.55, 0.55, 0.8]) * r
        try:
            from viser_3d_viewer import Viewer, ViewerConfig

            cfg = ViewerConfig(host=host, port=port, title=title or f"Robot placement · {result.arm_info['name']}", grid_size=4.0,
                               dark_mode="auto", control_width="large", home_target=tuple(map(float, c)),
                               home_distance=1.6 * r, home_direction=(1.0, -1.2, 0.8))
            self.viewer = Viewer(cfg)
            self.server = self.viewer.server
            self.viewer.camera.fit_home(tuple(map(float, lo)), tuple(map(float, hi)), direction=(1.0, -1.2, 0.8), margin=1.0)
        except ImportError:
            import viser

            self.viewer = None
            self.server = viser.ViserServer(host=host, port=port)
        self.url = f"http://{host}:{self.server.get_port()}/"
        self._build_gui()
        self._build_scene()
        self.refresh()
        if optimise_on_start:
            self.optimise()

    # ================================================================== GUI
    def _build_gui(self):
        g, grid = self.server.gui, self.grid
        n_or = grid.meta.get("n_orientations", 1)
        g.add_markdown(f"**Robot placement** — {self.result.arm_info['name']}: where to put the base so the arm covers the "
                       f"most of the box. Map: {len(grid.positions):,} grid points every {grid.step * 1000:.0f} mm, "
                       f"{grid.meta.get('orientations', '')}.", order=0)
        self.g_status = g.add_markdown("", order=1)

        with g.add_folder("Workspace box", order=10):
            b = self.box
            self.g_size = [g.add_slider(f"{n} (mm)", 50, 3000, 10, round(v * 1000)) for n, v in
                           zip(("Width", "Length", "Height"), b.size)]
            self.g_centre = [g.add_slider(f"Centre {a} (mm)", -3000, 3000, 10, round(v * 1000)) for a, v in zip("xyz", b.center)]
            self.g_box_yaw = g.add_slider("Box yaw (°)", -180, 180, 1, 0)
            self.g_step = g.add_slider("Sample step (mm)", 10, 200, 5, round(self.step * 1000),
                                       hint="Spacing of the box's sample points: coverage = covered points / all points")
        for h in (*self.g_size, *self.g_centre, self.g_box_yaw, self.g_step):
            h.on_update(lambda _e: self._box_changed())

        self.g_kind = g.add_dropdown("Workspace kind", KINDS, initial_value="reachable", order=20,
                                     hint="Which workspace must contain each box point (nested: each includes the next)")
        if not grid.oriented:
            self.g_kind.disabled = True
        self.g_secondary = g.add_dropdown("Then prefer", SECONDARY, initial_value="highest", order=21,
                                          hint="Among poses with the same coverage: base highest, lowest, or most margin")
        self.g_kind.on_update(lambda _e: self.refresh())
        self.g_secondary.on_update(lambda _e: self.refresh())
        body_hint = (grid.body.describe() if grid.body is not None else "no arm body in this result: not checked")
        self.g_clear = g.add_checkbox("Arm clear of the belt plane", initial_value=True, order=22,
                                      hint="The box's floor plane, extended: the arm's body (not its tool) stays above it. "
                                           + body_hint, disabled=grid.body is None)
        self.g_clearance = g.add_slider("Clearance (mm)", 0, 200, 5, 0, order=23,
                                        hint="The gap the body keeps above the belt plane", disabled=grid.body is None)
        self.g_clear.on_update(lambda _e: self.refresh())
        self.g_clearance.on_update(lambda _e: self.refresh())

        with g.add_folder("Base pose (world → base)", order=30):
            r = self.grid.reach_radius
            c = np.asarray(self.box.center)
            span = {"x": (c[0] - 2 * r, c[0] + 2 * r), "y": (c[1] - 2 * r, c[1] + 2 * r), "z": (c[2] - 2 * r, c[2] + 2 * r)}
            self.g_value, self.g_free, self.g_bounds = {}, {}, {}
            for i, n in enumerate(PARAMS):
                p = self.params[n]
                if n in span:
                    lo_ui, hi_ui, st = round(span[n][0] * 1000, -1), round(span[n][1] * 1000, -1), 5
                else:
                    lo_ui, hi_ui, st = -180, 180, 1
                val = float(np.clip(_to_ui(n, self.pose[i]), lo_ui, hi_ui))
                self.g_value[n] = g.add_slider(f"{n} ({UNITS[n]})", lo_ui, hi_ui, st, val)
                self.g_free[n] = g.add_checkbox(f"search {n}", initial_value=p.is_free,
                                                hint=f"Free: Optimise picks {n} within the bounds below. Off: {n} stays fixed.")
                b0 = float(np.clip(_to_ui(n, p.lo if p.is_free else -np.pi), lo_ui, hi_ui))
                b1 = float(np.clip(_to_ui(n, p.hi if p.is_free else np.pi), lo_ui, hi_ui))
                self.g_bounds[n] = g.add_multi_slider(f"{n} bounds ({UNITS[n]})", lo_ui, hi_ui, st, (b0, b1),
                                                      disabled=not p.is_free)
                self.g_value[n].on_update(lambda _e: self._pose_changed())
                self.g_free[n].on_update(lambda _e, n=n: self._free_toggled(n))

        self.g_optimise = g.add_button("Optimise", color="green", order=40,
                                       hint="Fill the free params with the base pose that covers the most of the box")
        self.g_optimise.on_click(lambda _e: self.optimise())
        self.g_result = g.add_markdown("*Optimise to fill the free params.*", order=41)
        self.g_options_folder = g.add_folder("Options (click to apply)", order=42)

        with g.add_folder("Slices", order=50):
            self.g_slice_axis = g.add_dropdown("Slice across", SLICE_AXES, initial_value="height (z)",
                                               hint="A plane through the box, across one of its axes")
            self.g_slice = g.add_slider("Slice (layer)", 1, 2, 1, 1, hint="Which layer of the box's sample points")
            self.g_slice_step = g.add_button_group("Step", ("◀ previous", "next ▶"))
            self.g_slice_md = g.add_markdown("")
            self.g_all_slices = g.add_checkbox("All slices (every gap, 3-D)", initial_value=False,
                                               hint="Every box point the arm does not cover, as a red dot, through the whole box")
        self.g_slice_axis.on_update(lambda _e: self._slice_axis_changed())
        self.g_slice.on_update(lambda _e: self._draw_slice())
        self.g_slice_step.on_click(lambda e: self._step_slice(-1 if "previous" in e.target.value else 1))
        self.g_all_slices.on_update(lambda _e: self._draw_slice())

        with g.add_folder("Robot", order=60, expand_by_default=False):
            self.g_arm_pose = g.add_dropdown("Arm pose", ARM_POSES, initial_value=ARM_POSES[0])
            self.g_opacity = g.add_slider("Opacity", 0.1, 1.0, 0.05, 1.0)
        self.g_arm_pose.on_update(lambda _e: self.refresh())
        self.g_opacity.on_update(lambda _e: self._draw_robot())

        with g.add_folder("What the numbers mean", order=70, expand_by_default=False):
            cols = level_colors()
            kinds = "\n".join(f"- {swatch_html(cols[k])} **{KIND_LABELS[kind]}**: {KIND_MEANINGS[kind]}."
                              for kind, k in (("reachable", 3), ("top_down_any", 3), ("top_down", 4), ("hemisphere", 5),
                                              ("dexterous", 6)))
            g.add_markdown(
                "**Coverage**: the share of the box's sample points (a lattice every *Sample step*) that fall in a grid "
                "voxel of the chosen workspace kind, once moved into the arm's base frame. Nearest voxel: the answer is "
                f"as fine as the map ({grid.step * 1000:.0f} mm).\n\n**Workspace kinds** (nested, each includes the next; "
                "judged against the world's straight down, wherever the base is tilted):\n"
                f"{kinds}\n\n**Margin**: over the covered points, the mean share of all {n_or} sampled orientations the arm "
                "reaches there (1 = every orientation works: far from the workspace's edge).\n\n**Then prefer**: among poses "
                "with the same coverage, *highest* / *lowest* base, or *most margin*.\n\n**Keep-out**: the base never sits "
                "inside the box (grown 50 mm).\n\n**Arm clear of the belt plane**: the box's floor plane, extended (blue lines). "
                "A point counts only if a checked solution reaches it with the arm's body at least *Clearance* above "
                "it; the tool (the parts that move rigidly with the tool frame) may touch it. "
                + (grid.body.describe().capitalize() if grid.body is not None else "This result has no arm body: not checked.")
                + "\n\n" + (
                    "**Tilted base:** the map samples approach directions on rings; with roll or pitch ≠ 0, *top down* and "
                    "*hemisphere* need a sampled approach within 2° of the world's down, else they are judged as *dexterous* "
                    "there (no data for that approach, so the strictest claim); the status line says how far off it is."
                    if grid.oriented else "**Position-only arm:** only *reachable* applies."))

    # ================================================================== state from the GUI
    def _read_box(self) -> WorkBox:
        return WorkBox(size=tuple(h.value / 1000 for h in self.g_size), center=tuple(h.value / 1000 for h in self.g_centre),
                       yaw=float(np.radians(self.g_box_yaw.value)))

    def _read_params(self) -> dict[str, Param]:
        out = {}
        for i, n in enumerate(PARAMS):
            v = _from_ui(n, self.g_value[n].value)
            if self.g_free[n].value:
                lo, hi = self.g_bounds[n].value
                out[n] = Param.free(_from_ui(n, lo), _from_ui(n, hi), v)
            else:
                out[n] = Param.fixed(v)
        return out

    def _box_changed(self):
        if self._muted:
            return
        self.box = self._read_box()
        self.step = self.g_step.value / 1000
        self._slice_axis_changed(redraw=False)
        self.refresh()

    def _pose_changed(self):
        if self._muted:
            return
        self.pose = np.array([_from_ui(n, self.g_value[n].value) for n in PARAMS])
        self.refresh()

    def _free_toggled(self, n: str):
        self.g_bounds[n].disabled = not self.g_free[n].value

    def set_pose(self, pose):
        with self.lock:
            self._muted = True
            for i, n in enumerate(PARAMS):
                h = self.g_value[n]
                h.value = float(np.clip(round(_to_ui(n, pose[i]), 1), h.min, h.max))
            self._muted = False
            self.pose = np.asarray(pose, float).copy()
        self.refresh()

    # ================================================================== maths
    def _floor(self) -> tuple[bool, float]:
        return bool(self.g_clear.value), float(self.g_clearance.value) / 1000.0

    def current(self):
        clear, gap = self._floor()
        return place(self.grid, self.box, self.pose, kind=self.g_kind.value, secondary=self.g_secondary.value, step=self.step,
                     clear_floor=clear, clearance=gap)

    def optimise(self):
        with self.lock:
            self.g_optimise.disabled = True
            self.g_result.content = "*Optimising…*"
            try:
                clear, gap = self._floor()
                self.search = optimise(self.grid, self.box, params=self._read_params(), kind=self.g_kind.value,
                                       secondary=self.g_secondary.value, step=self.step, clear_floor=clear, clearance=gap)
            finally:
                self.g_optimise.disabled = False
            s = self.search
            self._search_inputs = self._inputs()
            free = ", ".join(s.free) or "nothing (every param is fixed)"
            self.g_result.content = (f"**Best**: {s.best.describe()}.\n\nSearched {free}: {s.evaluated:,} poses in "
                                     f"{s.seconds:.1f} s. {self._ties_line(s)}")
            self._build_options()
        self.set_pose(s.best.pose)

    def _inputs(self) -> tuple:
        return (self.box, self.step, self.g_kind.value, self.g_secondary.value, self._floor())

    def _ties_line(self, s: Search) -> str:
        if s.best.covered == 0:
            return "**No pose within the bounds covers any of the box** in this workspace kind: widen the bounds or pick another kind."
        ties = s.ties()
        if len(ties) > 1:
            return f"**{len(ties)} distinct poses cover {s.best.coverage * 100:.1f} %**: ranked by *{s.best.secondary}* below."
        return "No other distinct pose found covers as much."

    def _build_options(self):
        for h in self._option_buttons:
            h.remove()
        self._option_buttons = []
        s = self.search
        opts = s.options[:MAX_OPTIONS]
        angled = any(np.any(np.abs(o.pose[3:]) > 1e-9) for o in opts)
        rows = ("| # | covers | base x, y, z mm |" + (" r/p/y ° |" if angled else "") + " margin |\n|---|---|---|"
                + ("---|" if angled else "") + "---|\n")
        for k, o in enumerate(opts):
            x, y, z = (o.pose[:3] * 1000).round()
            r, p, w = np.degrees(o.pose[3:]).round()
            tie = "=" if o.coverage >= s.best.coverage - 1e-12 else ""
            ang = f" {r:+.0f}/{p:+.0f}/{w:+.0f} |" if angled else ""
            rows += f"| **{k + 1}**{tie} | {o.coverage * 100:.1f}% | {x:+.0f}, {y:+.0f}, {z:+.0f} |{ang} {o.margin:.2f} |\n"
        rows += "\n*=* covers as much as the best. Ranked by coverage, then *" + s.best.secondary + "*."
        with self.g_options_folder:
            self._option_buttons.append(self.server.gui.add_markdown(rows))
            group = self.server.gui.add_button_group("Apply option", tuple(str(k + 1) for k in range(len(opts))))
            group.on_click(lambda e: self.apply_option(int(e.target.value) - 1))
            self._option_buttons.append(group)

    def apply_option(self, k: int):
        if self.search is not None and k < len(self.search.options):
            self.set_pose(self.search.options[k].pose)

    # ================================================================== drawing
    def _build_scene(self):
        s = self.server.scene
        self.robot = s.add_frame("/robot", axes_length=0.12, axes_radius=0.005)
        s.add_label("/robot/label", "base", position=(0.0, 0.0, -0.03))
        self.mesh_handles = []
        arm = self.arm
        for i, m in enumerate(arm.meshes if arm is not None else ()):
            if m.faces is None:
                continue
            color = m.color or ((200, 203, 208) if mesh_role(m) != "collision" else COLLISION_MESH_RGB)
            h = s.add_mesh_simple(f"/robot/mesh/{i}", np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32),
                                  color=tuple(int(c) for c in color), visible=False, side="double")
            self.mesh_handles.append((i, h))
        # WHY visual if any part has one: these are the arm's own meshes; collision hulls only when it has nothing else
        roles = {mesh_role(arm.meshes[i]) for i, _ in self.mesh_handles}
        self.model_show = "visual" if roles & {"visual", "both"} else "collision"
        self._slice_axis_changed(redraw=False)
        if self._axis() is not None:  # open on the middle layer
            self._muted = True
            self.g_slice.value = (len(self._layers(self._axis())) + 1) // 2
            self._muted = False

    def refresh(self):
        with self.lock:
            self.placement = self.current()
            self.robot.position = tuple(float(v) for v in self.pose[:3])
            self.robot.wxyz = tuple(float(v) for v in _wxyz(pose_matrix(self.pose)[:3, :3]))
            self.server.scene.add_line_segments("/box/edges", self.box.edges().astype(np.float32),
                                                np.array(BOX_EDGE, np.uint8), thickness=1.5, thickness_units="screen")
            self._draw_belt()
            self._draw_robot()
            self._draw_status()  # after the robot: it reports the drawn body's lowest point
            self._draw_slice()

    def _draw_status(self):
        pl = self.placement
        kind = KIND_LABELS[self.g_kind.value]
        line = (f"**Now:** {kind} covers **{pl.coverage * 100:.1f} %** of the box ({pl.covered:,} of {pl.total:,} points) · "
                f"base z {pl.pose[2] * 1000:+.0f} mm · margin {pl.margin:.2f}")
        if not pl.allowed:
            line += "\n\n⚠ The base is inside the box (keep-out): Optimise never picks this."
        if (self.grid.oriented and self.g_kind.value in ("top_down_any", "top_down", "hemisphere")
                and pl.approach_error_deg > self.grid.approach_tol_deg):
            line += (f"\n\n⚠ No sampled approach is within {self.grid.approach_tol_deg:.0f}° of the world's down in this tilted "
                     f"base (nearest: {pl.approach_error_deg:.0f}° off): the map has no data for that approach, so "
                     f"{KIND_LABELS[self.g_kind.value]} is judged as dexterous here (every sampled orientation). Tilt by a multiple "
                     "of the map's ring step for a true top down.")
        clear, gap = self._floor()
        if clear and self.grid.body is None:
            line += "\n\nBelt plane **not checked**: this result has no arm body."
        elif getattr(self, "drawn_q", None) is not None and self.grid.body is not None:
            low = body_lowest_z(self.grid, self.drawn_q, self.pose)
            floor = self.box.floor_z
            ok = low >= floor + gap - 1e-9
            line += (f"\n\n{'✓' if ok else '⚠'} Drawn arm's body: lowest point z **{low * 1000:+.0f} mm**, belt plane "
                     f"{floor * 1000:+.0f} mm ({(low - floor) * 1000:+.0f} mm{', clearance ' + f'{gap * 1000:.0f} mm' if gap else ''})"
                     + ("" if clear else " · *belt plane check off*"))
        if self.search is not None and getattr(self, "_search_inputs", None) != self._inputs():
            line += "\n\n*The options below are from before the box / kind / preference changed: Optimise again.*"
        self.g_status.content = line

    def _draw_robot(self):
        s = self.server.scene
        which = self.g_arm_pose.value
        q = None
        self.drawn_q = None
        if self.arm is not None and which != "hidden":
            if which == "home":
                q = np.asarray(self.arm.meta.get("home", np.zeros(self.arm.dof)), float)
            else:
                clear, gap = self._floor()
                got = arm_posture(self.result, self.grid, self.box, self.pose, self.g_kind.value, clear_floor=clear, clearance=gap)
                q = None if got is None else np.asarray(got[0], float)
                if got is not None:
                    s.add_icosphere("/robot/target", radius=max(self.grid.step * 0.12, 0.008), color=(255, 196, 0),
                                    position=tuple(float(v) for v in got[1]))
        if q is None or which != ARM_POSES[0]:
            try:
                s.remove_by_name("/robot/target")
            except Exception:
                pass
        self.drawn_q = q
        if q is None:
            for _i, h in self.mesh_handles:
                h.visible = False
            try:
                s.remove_by_name("/robot/skeleton")
            except Exception:
                pass
            return
        if not self.mesh_handles:  # WHY the skeleton only when the arm has no meshes at all
            chain = self.arm.chain(q[None])[0]
            segs = np.stack([chain[:-1], chain[1:]], axis=1)
            s.add_line_segments("/robot/skeleton", segs.astype(np.float32), np.array((40, 44, 52), np.uint8), thickness=6.0, thickness_units="screen")
            return
        T = np.asarray(self.arm.mesh_poses(q[None]), float)[0]
        meshes = [self.arm.meshes[i] for i, _ in self.mesh_handles]
        styles = model_styles(meshes, self.model_show, set())
        for (i, h), m, (visible, color) in zip(self.mesh_handles, meshes, styles):
            if not np.all(np.isfinite(T[i])):
                h.visible = False
                continue
            h.position = tuple(float(v) for v in T[i, :3, 3])
            h.wxyz = tuple(float(v) for v in _wxyz(T[i, :3, :3]))
            base = m.color or ((200, 203, 208) if mesh_role(m) != "collision" else COLLISION_MESH_RGB)
            h.color = tuple(int(c) for c in (color or base))
            h.opacity = mesh_opacity(m, self.model_show, False, float(self.g_opacity.value))
            h.visible = visible

    # ------------------------------------------------------------------ slices
    def _axis(self) -> int | None:
        v = self.g_slice_axis.value
        return None if v == "none" else SLICE_AXES.index(v) - 1

    def _layers(self, axis: int) -> np.ndarray:
        """The box-local coordinates of its sample layers along `axis`."""
        return np.unique(np.round(self.box.local_points(self.step)[:, axis], 9))

    def _slice_axis_changed(self, redraw: bool = True):
        axis = self._axis()
        self._muted = True
        if axis is None:
            self.g_slice.disabled = True
        else:
            n = len(self._layers(axis))
            self.g_slice.disabled = n < 2
            self.g_slice.max = max(n, 2)
            self.g_slice.value = int(np.clip(self.g_slice.value if self.g_slice.value <= n else (n + 1) // 2, 1, n))
        self._muted = False
        if redraw:
            self._draw_slice()

    def _step_slice(self, d: int):
        if self._axis() is None:
            return
        n = len(self._layers(self._axis()))
        self.g_slice.value = int(np.clip(self.g_slice.value + d, 1, n))

    def _draw_slice(self):
        if self._muted:
            return
        with self.lock:
            s, box, grid = self.server.scene, self.box, self.grid
            kind = self.g_kind.value
            pts_local = box.local_points(self.step)
            pts = box.to_world(pts_local)
            clear, gap = self._floor()
            covered = covered_mask(grid, pts, self.pose, kind, floor_z=box.floor_z if clear else None, clearance=gap)
            axis = self._axis()
            T = pose_matrix(self.pose)
            approach_b = T[:3, :3].T @ np.asarray(WORLD_DOWN)
            gaps = ~covered
            if axis is None:
                for name in ("/slice/cells", "/slice/outline"):
                    self._remove(name)
                self.g_slice_md.content = f"{int(gaps.sum()):,} box points not covered ({KIND_LABELS[kind]})."
                in_layer = np.zeros(len(pts), bool)
            else:
                layers = self._layers(axis)
                k = int(np.clip(self.g_slice.value, 1, len(layers))) - 1
                at = layers[k]
                in_layer = np.abs(pts_local[:, axis] - at) < self.step / 2
                u, v = [a for a in range(3) if a != axis]
                # the raster: the box's section grown by the arm's reach (clipped to where the map has anything)
                reach_w = (grid.positions[grid.mask("reachable")] @ T[:3, :3].T) + T[:3, 3]
                reach_l = box.to_local(reach_w) if len(reach_w) else np.zeros((0, 3))
                hs = np.asarray(box.size) / 2
                lo = np.minimum(-hs, reach_l.min(0) if len(reach_l) else -hs) - grid.step
                hi = np.maximum(hs, reach_l.max(0) if len(reach_l) else hs) + grid.step
                pitch = max(grid.step / 2, float(max(hi[u] - lo[u], hi[v] - lo[v])) / MAX_TILES)
                au = np.arange(lo[u], hi[u] + 1e-9, pitch)
                av = np.arange(lo[v], hi[v] + 1e-9, pitch)
                U, V = np.meshgrid(au, av, indexing="ij")
                local = np.zeros((U.size, 3))
                local[:, u], local[:, v], local[:, axis] = U.ravel(), V.ravel(), at
                world = box.to_world(local)
                idx = grid.lookup((world - T[:3, 3]) @ T[:3, :3])
                lv = np.where(idx >= 0, grid.levels(approach_b)[np.where(idx >= 0, idx, 0)], 0)
                keep = lv > 0
                if keep.any():
                    self._draw_slice_image(lv.reshape(U.shape), au, av, axis, at, pitch)
                else:
                    self._remove("/slice/cells")
                # the box's section on this plane, drawn bold
                corners = []
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    c = np.zeros(3)
                    c[u], c[v], c[axis] = a * hs[u], b * hs[v], at
                    corners.append(c)
                corners = box.to_world(np.array(corners))
                segs = np.stack([np.stack([corners[i], corners[(i + 1) % 4]]) for i in range(4)])
                s.add_line_segments("/slice/outline", segs.astype(np.float32), np.array(SLICE_EDGE, np.uint8), thickness=3.0, thickness_units="screen")
                world_at = box.to_world(np.eye(3)[axis] * at)[axis] if box.yaw == 0 or axis == 2 else None
                where = (f"{'xyz'[axis]} = {world_at * 1000:+.0f} mm" if world_at is not None
                         else f"{at * 1000:+.0f} mm from the box centre")
                lc = level_colors()
                legend = " ".join(f"{swatch_html(lc[k])} {LEVEL_NAMES[k]}" for k in (3, 4, 5, 6))
                self.g_slice_md.content = (f"Layer {k + 1} of {len(layers)} · {where}: **{int((gaps & in_layer).sum())}** of "
                                           f"{int(in_layer.sum())} box points not covered "
                                           f"({swatch_html(GAP)} red). Reach map on the plane: {legend} "
                                           f"(judged against the world's down).")
            show = gaps if self.g_all_slices.value else gaps & in_layer
            if show.any():
                n = int(show.sum())
                rad = max(min(self.step * 0.22, 0.02), 0.004)
                ico_v, ico_f = _icosphere()
                s.add_batched_meshes_simple("/gaps", (ico_v * rad).astype(np.float32), ico_f,
                                            batched_wxyzs=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
                                            batched_positions=pts[show].astype(np.float32),
                                            batched_colors=np.tile(np.array(GAP, np.uint8), (n, 1)), lod="off")
            else:
                self._remove("/gaps")

    def _draw_slice_image(self, lv: np.ndarray, au: np.ndarray, av: np.ndarray, axis: int, at: float, pitch: float):
        """The slice as ONE flat textured image in the plane: a cell per raster point, coloured by workspace level,
        transparent where nothing is reachable, a faint border per cell.

        WHY an image, not tiles or points: lit tiles washed the viridis levels out to pastel under the viewer's
        lights, and camera-facing square points made the plane a jumble at an oblique view (both seen
        2026-12-05). An image is flat, in the plane, and shows the exact colours."""
        f = 8  # pixels per cell
        cols = level_colors()
        rgba = np.zeros(lv.shape + (4,), np.uint8)
        for k, rgb in cols.items():
            rgba[lv == k, :3] = rgb
        rgba[..., 3] = np.where(lv > 0, 235, 0)
        img = np.repeat(np.repeat(rgba, f, axis=0), f, axis=1)
        edge = np.zeros(img.shape[:2], bool)
        edge[::f, :], edge[:, ::f] = True, True
        img[edge, :3] = (img[edge, :3] * 0.72).astype(np.uint8)
        # columns along the plane's first axis, rows along its second; viser draws row 0 at the plane's -v edge
        # (checked 2026-12-05 against the red gaps, which are computed in world coordinates, on an off-centre base)
        img = np.ascontiguousarray(np.transpose(img, (1, 0, 2)))
        u, v = [a for a in range(3) if a != axis]
        e = np.eye(3)
        normal = np.cross(e[u], e[v])
        R = self.box.rotation @ np.column_stack([e[u], e[v], normal])
        centre = np.zeros(3)
        centre[u], centre[v], centre[axis] = (au[0] + au[-1]) / 2, (av[0] + av[-1]) / 2, at
        self.server.scene.add_image("/slice/cells", img, render_width=len(au) * pitch, render_height=len(av) * pitch,
                                    wxyz=tuple(float(x) for x in _wxyz(R)),
                                    position=tuple(float(x) for x in self.box.to_world(centre[None])[0]), cast_shadow=False,
                                    receive_shadow=False)

    def _draw_belt(self):
        """The belt plane: the box's floor, extended by the arm's reach round the box, as faint blue lines every
        100 mm. WHY lines, not a translucent sheet: a sheet hid the slice image behind it at grazing views
        (transparent-on-transparent draw order, seen 2026-12-05)."""
        if not self.g_clear.value or self.grid.body is None:
            self._remove("/belt")
            return
        r = self.grid.reach_radius
        hw, hl = self.box.size[0] / 2 + r, self.box.size[1] / 2 + r
        z = -self.box.size[2] / 2  # box-local floor
        segs = [[[x, -hl, z], [x, hl, z]] for x in np.arange(-hw, hw + 1e-9, 0.1)]
        segs += [[[-hw, y, z], [hw, y, z]] for y in np.arange(-hl, hl + 1e-9, 0.1)]
        world = self.box.to_world(np.asarray(segs, float).reshape(-1, 3)).reshape(-1, 2, 3)
        self.server.scene.add_line_segments("/belt", world.astype(np.float32), np.array(BELT, np.uint8), thickness=1.0,
                                            thickness_units="screen")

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
            self.server.stop()


def _icosphere() -> tuple[np.ndarray, np.ndarray]:
    """A unit icosahedron subdivided once (42 vertices): a cheap round dot."""
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1),
         (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    mid = {}

    def m(a, b):
        key = (min(a, b), max(a, b))
        if key not in mid:
            p = verts[a] + verts[b]
            verts.append(p / np.linalg.norm(p))
            mid[key] = len(verts) - 1
        return mid[key]

    faces = []
    for a, b, c in f:
        ab, bc, ca = m(a, b), m(b, c), m(c, a)
        faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.array(verts), np.array(faces, np.uint32)


def cli(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="robot_reach placement", description="Robot placement over a box workspace")
    ap.add_argument("folder", type=Path, help="a saved reach result (robot_reach.load)")
    ap.add_argument("--box", help="width,length,height in m (default: a fraction of the arm's reach)")
    ap.add_argument("--centre", help="x,y,z of the box centre in m (default: on the floor at the origin)")
    ap.add_argument("--step", type=float, default=0.05, help="box sample step, m")
    ap.add_argument("--kind", choices=KINDS, default="reachable")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-view", action="store_true", help="optimise x, y, z for every kind, print, exit")
    ap.add_argument("--belt-off", action="store_true", help="do not keep the arm's body above the box's floor plane")
    ap.add_argument("--clearance", type=float, default=0.0, help="gap the body keeps above the belt plane, mm")
    a = ap.parse_args(argv)
    from . import load

    result = load(a.folder)
    grid = ReachGrid.from_result(result)
    box = default_box(grid)
    if a.box:
        w, l, h = (float(v) for v in a.box.split(","))
        box = WorkBox(size=(w, l, h), center=(0.0, 0.0, h / 2))
    if a.centre:
        box = WorkBox(size=box.size, center=tuple(float(v) for v in a.centre.split(",")))
    if a.no_view:
        print(f"{result.arm_info['name']}: box {box.size} m at {box.center}, step {a.step} m, map step {grid.step:.3f} m")
        for kind in KINDS if grid.oriented else ("reachable",):
            for sec in SECONDARY:
                s = optimise(grid, box, kind=kind, secondary=sec, step=a.step, clear_floor=not a.belt_off,
                             clearance=a.clearance / 1000)
                print(f"  {kind:10s} {sec:12s} {s.best.describe()}  ({len(s.ties())} tie(s), {s.seconds:.1f} s)", flush=True)
        return 0
    viewer = PlacementViewer(result, host=a.host, port=a.port, box=box, step=a.step)
    if a.belt_off:
        viewer.g_clear.value = False
    if a.clearance:
        viewer.g_clearance.value = a.clearance
    if a.kind != "reachable":
        viewer.g_kind.value = a.kind
    viewer.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
