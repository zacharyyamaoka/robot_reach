"""The pick IK debugger: an arm over a looked-at scene, its grasp proposals as clickable claw sections, and every IK solution of the one you
click - each with every check it passes or fails - beside a reach map of where grasps are reachable at all.

    from robot_reach.pick_viewer import PickViewer
    PickViewer(source).run()          # source: a PickSource (looks, load, solve, retarget, reach) - the arm's adapter

Zach, 2026-12-01: "debugging the IK solutions for the picking. It's really about kind of like reachability ... show the grasp proposals, and
then I can click on them, and then it will solve the pose for that thing, and I can click through the different solutions." And on the
Rerun version: "show the top 1 on each object, and then I can click those and the robot will go there"; every check named in plain words
with a tooltip; only the links that break a rule coloured red; an unreached five-bar still drawn, red, with the miss.

The viewer is robot-agnostic, like rest_viewer: everything about the arm comes through ``PickSource`` (the arm's own IK, its own checks, its
own parts). The arm-specific adapter lives with the arm (bam_fb_v2: bam_ws ``bam_rack_twin.pick_ik``), never here.

House style (viser-3d-viewer): loopback, no logo, ViewCube, panel docked right, READY line.
"""

from __future__ import annotations

import argparse
import html
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .codes import colormap_rgb

OPENING_DEBOUNCE_S = 0.2  # the opening slider solves once it has rested this long
INK = (40, 44, 52)
MUTED = (150, 156, 166)
BELT = (205, 210, 218)
PROBLEM = (214, 40, 40)
FINE = (46, 160, 67)
UNKNOWN = (150, 156, 166)
FIXED_JAW = (52, 64, 84)  # the fixed jaw: dark slate, never the moving jaw's colour (Zach's "fixed jaw distinct")
MOVING_JAW = (40, 120, 220)
HAND = (110, 118, 130)
SELECTED = (240, 170, 0)
ARM = (176, 182, 192)
BAND = (46, 140, 84)
KEEP_OUT = (230, 150, 60)


# ====================================================================== the contract


@dataclass(frozen=True)
class Check:
    """One check on one solution: ``ok`` True / False / None (not judged), ``why`` the measured value against the limit, ``title`` the plain
    words, ``hint`` the tooltip (what it tests, where the limit comes from), ``kind`` "solver" (no IK answer), "policy" or "scene"."""

    name: str
    ok: bool | None
    why: str = ""
    title: str = ""
    hint: str = ""
    kind: str = ""

    @property
    def mark(self) -> str:
        return {True: "✓", False: "✗", None: "–"}[self.ok]


@dataclass(frozen=True)
class PickSolution:
    """One IK solution of a grasp: its branch in words, every check, and the arm's parts posed (part name -> 4x4 world). ``reached`` False:
    the arm cannot take this branch and the parts show the nearest pose it has (drawn, never a solution); ``bad_parts`` are drawn red."""

    label: str
    checks: tuple[Check, ...]
    part_poses: dict[str, np.ndarray] | None = None
    reached: bool = True
    bad_parts: tuple[str, ...] = ()
    joints_deg: dict[str, float] = field(default_factory=dict)
    note: str = ""
    preferred: bool = False  # the branch the arm's planner itself uses
    # 6-DOF poses that explain where the IK was asked to go: (label, 4x4 world) - e.g. the grasp pose and the mounts its offsets give
    frames: tuple[tuple[str, np.ndarray], ...] = ()
    # the branch this solution is, per axis of PickScene.branch_axes (axis -> option), for the stepper's masks
    branch: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.reached and all(c.ok is not False for c in self.checks)

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.ok is False]


@dataclass(frozen=True)
class GraspProposal:
    """One grasp to try: ``target`` the grasp frame (4x4 world, origin the grasp centre), ``sections`` the hand drawn there as line segments
    by role ("fixed", "moving", "hand": (M, 2, 3) world each), its object and its rank among that object's proposals (0 = the top one)."""

    key: str
    object_id: str
    rank: int
    label: str
    target: np.ndarray
    sections: dict[str, np.ndarray] = field(default_factory=dict)
    summary: str = ""
    ok: bool | None = None  # does any solution pass every check (None: not solved yet)
    data: Any = None  # the source's own


@dataclass(frozen=True)
class KeepOut:
    label: str
    center: np.ndarray
    size: np.ndarray
    wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class ReachSlice:
    """Where grasps are reachable on a surface: ``points`` (N, 3) world, ``values`` (N,) the colour value (NaN: nothing reaches there),
    with its words and range."""

    points: np.ndarray
    values: np.ndarray
    label: str
    unit: str = ""
    cell_m: float = 0.01
    vmin: float = 0.0
    vmax: float = 1.0
    note: str = ""


@dataclass
class PickScene:
    title: str
    parts: list[tuple[str, np.ndarray, np.ndarray]]  # (part, vertices in the part's frame, faces)
    rest_poses: dict[str, np.ndarray]  # part -> 4x4 world: how the arm stands before anything is solved
    proposals: list[GraspProposal]
    cloud_xyz: np.ndarray | None = None
    cloud_rgb: np.ndarray | None = None
    keepouts: list[KeepOut] = field(default_factory=list)
    surface: np.ndarray | None = None  # (K, 3) polygon: the belt / table
    bands: list[tuple[str, np.ndarray]] = field(default_factory=list)  # (label, (K, 3) closed polyline): e.g. the proven band
    openings_mm: tuple[float, float, float, float] = (20.0, 70.0, 0.1, 50.0)  # (min, max, step, default)
    limits_md: str = ""
    count_md: str = ""  # how many solutions a grasp has and why ("N = 2 x 2 x 2 x 2 = 16")
    info_md: str = ""
    # the source's own switches on what the IK is asked (name, default, tooltip): passed to solve() as ``options``
    toggles: tuple[tuple[str, bool, str], ...] = ()
    # the IK's branch axes, as the IK picker's mask: (axis, ((option, selected by default), ...)[, locked]) - the ticked options go to
    # solve(mask={axis: {option, ...}}); a branch not selected comes back with a failed "mask" check, never hidden (Zach, 2026-12-01:
    # "3 lines each line with 2 check boxes. It matches basically like the Ik picker"). ``locked``: the boxes are shown greyed (the
    # five-bar's elbow: "the elbow is always fixed")
    branch_axes: tuple = ()
    # the IK ORDER PREFERENCE the source sorts solutions by - {"branches": ((key, words), ...), "ranks": (1..N per branch), "note": str,
    # "secondary": (name, default, tooltip) or absent}: the panel shows a number per branch and sends solve(preference={"ranks": {key:
    # rank}, "secondary": bool}) (Zach, 2026-12-02: "explicitly rank all of the solutions ... the robot arm, can basically define a IK
    # preference")
    preference: object = ()


class PickSource(Protocol):
    def looks(self) -> Sequence[str]: ...

    def load(self, look: str, progress: Callable[[str], None]) -> PickScene: ...

    def solve(self, look: str, proposal: GraspProposal, opening_mm: float, raw: bool = False,
              options: dict | None = None, mask: dict | None = None, preference: dict | None = None) -> list[PickSolution]:
        """Every IK solution of ``proposal`` (``raw``: without the source's own post-processing, e.g. a claw snap; ``options``: the
        scene's ``toggles`` by name, when it has any; ``mask``: the ticked branch options per axis, when the scene has branch_axes)."""
        ...

    def retarget(self, look: str, proposal: GraspProposal, opening_mm: float, target: np.ndarray | None = None) -> GraspProposal: ...

    def reach(self, look: str, opening_mm: float, progress: Callable[[str], None]) -> ReachSlice | None: ...


# ====================================================================== helpers


def _wxyz(R: np.ndarray) -> np.ndarray:
    from robot_msgs.geometry.rotations import quat_from_matrix, xyzw_to_wxyz

    return xyzw_to_wxyz(quat_from_matrix(np.asarray(R, float)))


def solution_choices(solutions: Sequence[PickSolution], shown: Sequence[int] | None = None) -> tuple[str, ...]:
    """The Solution dropdown's options for the ``shown`` indices (default: all): '3/8 ✓ ...' - unique, in order."""

    n = len(solutions)
    shown = range(n) if shown is None else shown
    return tuple(f"{k + 1}/{n} {'✓' if solutions[k].ok else ('✗' if solutions[k].reached else '✗ unreached')} {solutions[k].label}"
                 for k in shown)


def masked(solutions: Sequence[PickSolution], masks: dict[str, set[str]]) -> list[int]:
    """The indices of ``solutions`` whose option on every masked axis is ticked (an axis a solution does not name never hides it)."""

    return [k for k, s in enumerate(solutions) if all(axis not in s.branch or s.branch[axis] in ticked for axis, ticked in masks.items())]


def checks_html(s: PickSolution) -> str:
    """The checks as one table: failed rows red (name and value), each row's tooltip the check's hint (Zach: "Please color the failed
    things here red")."""

    rows = []
    for c in s.checks:
        colour = "color:#d62828;font-weight:600;" if c.ok is False else ("opacity:0.7;" if c.ok is None else "")
        hint = html.escape(c.hint + (f" [{c.kind}]" if c.kind else ""), quote=True)
        value = html.escape(c.why or ("ok" if c.ok else "not judged"))
        rows.append(f'<tr title="{hint}" style="{colour}"><td style="padding:2px 6px 2px 0;vertical-align:top;word-break:break-word">{c.mark} '
                    f'{html.escape(c.title or c.name)}</td><td style="padding:2px 0;word-break:break-word">{value}</td></tr>')
    return ('<table style="width:100%;font-size:12px;border-collapse:collapse;table-layout:fixed">'
            '<colgroup><col style="width:42%"><col></colgroup>' + "".join(rows) + "</table>")


def proposal_choices(proposals: Sequence[GraspProposal]) -> tuple[str, ...]:
    return tuple(f"{p.object_id} #{p.rank + 1} · {p.label}" for p in proposals)


def visible_proposals(proposals: Sequence[GraspProposal], show_all: bool) -> list[GraspProposal]:
    """The top-ranked proposal per object (Zach: "show the top 1 on each object"), or every one."""

    return [p for p in proposals if show_all or p.rank == 0]


def checks_markdown(s: PickSolution) -> str:
    rows = ["| | check | value |", "|---|---|---|"]
    for c in s.checks:
        rows.append(f"| {c.mark} | {html.escape(c.title or c.name)} | {html.escape(c.why or ('ok' if c.ok else ''))} |")
    return "\n".join(rows)


def smooth_part(vertices, faces, colour, crease_deg: float = 35.0):
    """A part as a smooth-shaded trimesh (vertex normals averaged across faces meeting under ``crease_deg``, hard edges kept), or None
    without trimesh. WHY: a CAD mesh's per-face normals show every triangle; this is the look of viser's own URDF / mesh view."""

    try:
        import trimesh
    except ImportError:
        return None
    mesh = trimesh.Trimesh(np.asarray(vertices, float), np.asarray(faces, np.int64), process=True)
    try:
        trimesh.repair.fix_normals(mesh)  # consistent winding, so the averaged normals do not cancel (needs networkx)
    except Exception:  # noqa: BLE001 - shading is cosmetic: smooth what we have
        pass
    try:
        if hasattr(trimesh.graph, "smooth_shade"):  # trimesh 5; 4.x names it Trimesh.smoothed
            mesh = trimesh.graph.smooth_shade(mesh, angle=np.radians(crease_deg))
        else:
            mesh = mesh.smoothed(angle=np.radians(crease_deg))
    except Exception:  # noqa: BLE001 - shading is cosmetic: the unsmoothed mesh still draws
        pass
    material = trimesh.visual.material.PBRMaterial(baseColorFactor=[*map(int, colour), 255], metallicFactor=0.1, roughnessFactor=0.65)
    mesh.visual = trimesh.visual.TextureVisuals(material=material)
    return mesh


# ====================================================================== the viewer


class PickViewer:
    def __init__(self, source: PickSource, *, host: str = "127.0.0.1", port: int = 0, title: str = "Pick IK debugger",
                 look: str | None = None) -> None:
        self.source = source
        self.looks = list(source.looks())
        if not self.looks:
            raise ValueError("the source has no looks")
        try:
            from viser_3d_viewer import Viewer, ViewerConfig

            cfg = ViewerConfig(host=host, port=port, title=title, grid=False, dark_mode="auto", control_width="large",
                               home_target=(-0.25, 0.0, -0.55), home_distance=1.2, home_direction=(0.55, -0.9, 0.6))
            self.viewer = Viewer(cfg)
            self.server = self.viewer.server
        except ImportError:  # plain viser still works, without the house chrome
            import viser

            self.viewer = None
            self.server = viser.ViserServer(host=host, port=port)
        self.url = f"http://{host}:{self.server.get_port()}/"
        self.lock = threading.RLock()
        self.look: str | None = None
        self.scene: PickScene | None = None
        self.proposals: list[GraspProposal] = []
        self.selected: GraspProposal | None = None
        self.solutions: list[PickSolution] = []
        self.index = 0
        self.reach_slice: ReachSlice | None = None
        self._busy = 0
        self._generation = 0
        self._part_handles: dict[str, Any] = {}
        self._part_colour: dict[str, tuple] = {}
        self._layers: dict[str, list] = {}
        self._syncing = False  # WHY: setting a dropdown's options/value from code fires its on_update; that must not re-select
        self._proposal_handles: list = []
        self._check_handles: list = []
        self._gizmo = None
        self._gizmo_timer: threading.Timer | None = None
        self._build_gui()
        self.select_look(look or self.looks[0], wait=False)

    # ================================================================== GUI
    def _build_gui(self) -> None:
        g = self.server.gui
        g.add_markdown("**Pick IK debugger** · click a claw on an object; step through its IK solutions")
        self.h_status = g.add_markdown("Starting…")
        with g.add_folder("Look"):
            self.h_look = g.add_dropdown("Run / look", self.looks, initial_value=self.looks[0],
                                         hint="A real run folder: its planner is rebuilt from the run's own --plan-only argv (files only, no arm)")
            self.h_look.on_update(lambda _: self.select_look(self.h_look.value, wait=False))
            self.h_info = g.add_markdown("")
        with g.add_folder("Grasp"):
            self.h_all = g.add_checkbox("All proposals per object", False, hint="Off: only each object's top-ranked grasp")
            self.h_all.on_update(lambda _: self._draw_proposals())
            self.h_grasp = g.add_dropdown("Grasp", ("(loading)",), hint="The same as clicking its claw in the 3-D view")
            self.h_grasp.on_update(lambda _: self._grasp_from_dropdown())
            self.h_open = g.add_slider("Opening (mm)", min=20.0, max=70.0, step=0.1, initial_value=50.0,
                                       hint="The claw's gap at the tips; the planner's own opening walk narrows it when a grasp is refused")
            # WHY no Re-solve button (Zach, 2026-12-01: "just resolve live as it goes (the IK is super fast)"): every change re-solves
            self.h_open.on_update(lambda _: self._opening_moved())
            self.h_raw = g.add_checkbox("Raw (unsnapped)", False,
                                        hint="Show the IK's own solutions, without the claw snap (the jaws turned 180° where the wrist is past its stops)")
            self.h_raw.on_update(lambda _: self._solve_selected())
            self.h_drag = g.add_checkbox("Drag target", False, hint="A gizmo on the grasp: drag or turn it and it re-solves where you leave it")
            self.h_drag.on_update(lambda _: self._toggle_gizmo())
            self.h_limits = g.add_markdown("")
            self.h_toggle_folder = g.add_folder("What the IK is asked")
        self._toggles: dict[str, Any] = {}
        self._masks: dict[str, dict[str, Any]] = {}
        self._shown: list[int] = []
        self._marker_handles: list = []
        self._draw_lock = threading.RLock()
        self._open_waiter: threading.Thread | None = None
        self._open_due = 0.0
        self._pref: list = []
        self._solve_seq = 0
        with g.add_folder("Solutions"):
            self.h_count = g.add_markdown("")
            self.h_mask_folder = g.add_folder("IK solution mask")
            self.h_hidden = g.add_markdown("")
            self.h_solution = g.add_dropdown("Solution", ("(none)",))
            self.h_solution.on_update(lambda _: self._solution_from_dropdown())
            prev_next = g.add_button_group("Step", ("◀ Prev", "Next ▶"))
            prev_next.on_click(lambda e: self.step(-1 if e.target.value.startswith("◀") else 1))
            self.h_verdict = g.add_markdown("")
            self.h_checks_title = g.add_markdown("**Checks** · hover a row for what it tests; failed rows red")
            self.h_checks = g.add_html("")
        with g.add_folder("Reach map"):
            # WHY off by default (Zach, 2026-12-01: "by default reach map should be off"); computed the first time it is switched on
            self.h_reach_show = g.add_checkbox("Show reach map", False, hint="Where on the belt a grasp is reachable at all, coloured by margin")
            self.h_reach_show.on_update(lambda _: self._reach_toggled())
            self.h_reach_btn = g.add_button("Compute at this opening", hint="Recompute the reach map at the slider's opening (background)")
            self.h_reach_btn.on_click(lambda _: self._start_reach())
            self.h_reach_md = g.add_markdown("")
        with g.add_folder("Scene", expand_by_default=False):
            self.h_cloud = g.add_checkbox("Point cloud", True)
            self.h_cloud.on_update(lambda _: self._set_visible("cloud", self.h_cloud.value))
            self.h_keep = g.add_checkbox("Keep-out boxes", True)
            self.h_keep.on_update(lambda _: self._set_visible("keepout", self.h_keep.value))
            self.h_belt = g.add_checkbox("Belt plane", True)
            self.h_belt.on_update(lambda _: self._set_visible("surface", self.h_belt.value))
            self.h_band = g.add_checkbox("Bands", True, hint="The source's labelled regions on the belt (e.g. where held picks were)")
            self.h_band.on_update(lambda _: self._set_visible("band", self.h_band.value))
            self.h_frames = g.add_checkbox("Pose frames", True, hint="The grasp pose and the mounts its offsets give, as 6-DOF axes")
            self.h_arm = g.add_checkbox("Arm", True, hint="Hide the arm to see the claw sections, the frames and the cloud under it")
            self.h_arm.on_update(lambda _: self._draw_solution())
            self.h_frames.on_update(lambda _: self._draw_solution())
        self.h_pref_folder = g.add_folder("IK order preference")
        self._pref_handles: list = []
        self._pref_numbers: dict = {}
        self._pref_order: list = []
        self._pref_secondary = None

    def _status(self, text: str) -> None:
        self.h_status.content = text

    # ================================================================== work in the background
    def _run(self, name: str, fn: Callable[[], None]) -> threading.Thread:
        def wrapped():
            try:
                fn()
            except Exception as error:  # noqa: BLE001 - a viewer shows the error and keeps serving
                traceback.print_exc()
                self._status(f"**{name} failed:** {html.escape(str(error))[:400]}")
            finally:
                with self.lock:
                    self._busy -= 1

        thread = threading.Thread(target=wrapped, name=name, daemon=True)
        with self.lock:
            self._busy += 1  # WHY before start: wait_idle() right after a click must see the job
        thread.start()
        return thread

    def wait_idle(self, timeout: float = 600.0) -> None:
        t0 = time.monotonic()
        while self._busy and time.monotonic() - t0 < timeout:
            time.sleep(0.05)

    # ================================================================== look
    def select_look(self, look: str, *, wait: bool = True) -> None:
        self._generation += 1
        generation = self._generation

        def load():
            self._status(f"Loading **{html.escape(look)}**…")
            scene = self.source.load(look, lambda text: self._status(html.escape(text)))
            if generation != self._generation:
                return
            with self.lock:
                self.look, self.scene = look, scene
                self.proposals = list(scene.proposals)
                self.reach_slice = None
            lo, hi, step, default = scene.openings_mm
            self.h_open.min, self.h_open.max, self.h_open.step = lo, hi, step
            self.h_open.value = default
            self.h_info.content = scene.info_md
            self.h_limits.content = scene.limits_md
            self._build_toggles(scene)
            self._build_masks(scene)
            self._build_preference(scene)
            self._draw_scene()
            self._draw_proposals()
            # the first object's top grasp: the source lists the look's own target first (what the run tried to pick)
            top = next((p for p in self.proposals if p.rank == 0), None)
            if top is not None:
                self.select(top, wait=True)
            self._status(f"**{html.escape(look)}** · {len(self.proposals)} grasp proposals · click a claw")
            if self.h_reach_show.value:
                self._reach_job(look, float(self.h_open.value), generation)

        thread = self._run("load", load)
        if wait:
            thread.join()

    def _build_toggles(self, scene: PickScene) -> None:
        for name in list(self._toggles):
            self._toggles.pop(name).remove()
        self.h_toggle_folder.visible = bool(scene.toggles)  # an empty folder says nothing
        with self.h_toggle_folder:
            for name, default, hint in scene.toggles:
                handle = self.server.gui.add_checkbox(name, bool(default), hint=hint or None)
                handle.on_update(lambda _: self._solve_selected())
                self._toggles[name] = handle

    def _build_masks(self, scene: PickScene) -> None:
        for boxes in self._masks.values():
            for handle in boxes.values():
                handle.remove()
        self._masks = {}
        with self.h_mask_folder:
            for spec in scene.branch_axes:
                axis, options = spec[0], spec[1]
                locked = bool(spec[2]) if len(spec) > 2 else False
                self._masks[axis] = {}
                for option, default in options:
                    handle = self.server.gui.add_checkbox(f"{axis}: {option}", bool(default), disabled=locked,
                                                          hint="fixed: the arm is built in this branch" if locked else
                                                          "Unticked: its solutions leave the dropdown (counted as hidden) and fail 'mask: not selected'")
                    handle.on_update(lambda _, a=axis, h=handle: self._mask_changed(a, h))
                    self._masks[axis][option] = handle

    def _mask_changed(self, axis: str, handle) -> None:
        """At least one box per axis (Zach, 2026-12-02: "the J1 root should enforce that at least one check box is done"): unticking the
        last re-ticks it, with a note; otherwise the mask is part of the IK's question - re-solve live."""

        if not any(h.value for h in self._masks.get(axis, {}).values()):
            handle.value = True
            self._status(f"*{html.escape(axis)}: at least one box stays ticked*")
            return
        self._solve_selected()

    def masks(self) -> dict[str, set[str]]:
        return {axis: {option for option, h in boxes.items() if h.value} for axis, boxes in self._masks.items()}

    def _refresh_shown(self, keep: bool = True) -> None:
        with self.lock:
            # WHY the dropdown follows the mask (Zach, 2026-12-02: "depending on what solutions you want to see you should change what
            # solutions show up in the drop down"): a masked branch still carries its failed "mask" check, counted, but is not listed
            self._shown = masked(self.solutions, self.masks()) if self._masks else list(range(len(self.solutions)))
            if self._shown and (not keep or self.index not in self._shown):
                self.index = next((k for k in self._shown if self.solutions[k].ok), self._shown[0])
        hidden = len(self.solutions) - len(self._shown)
        self.h_hidden.content = f"{hidden} hidden by the mask" if hidden else ""
        self._syncing = True
        try:
            self.h_solution.options = solution_choices(self.solutions, self._shown) or ("(none)",)
        finally:
            self._syncing = False
        self._draw_solution()

    def _build_preference(self, scene: PickScene) -> None:
        """The IK order preference editor: one number per IK branch, its rank 1..N (Zach, 2026-12-02: "explicitly rank all of the
        solutions ... assign 8 numbers 1 - 8"). Setting a branch to rank r moves it there and shifts the rest; the source re-sorts."""

        for h in self._pref_handles:
            h.remove()
        self._pref_handles, self._pref_numbers, self._pref_secondary = [], {}, None
        spec = dict(scene.preference) if scene.preference else {}
        if not spec.get("branches"):
            self.h_pref_folder.visible = False
            return
        self._pref_order = [key for key, _ in sorted(zip((k for k, _ in spec["branches"]), spec["ranks"]), key=lambda kr: kr[1])]
        labels = dict(spec["branches"])
        n = len(self._pref_order)
        self.h_pref_folder.visible = True
        with self.h_pref_folder:
            self._pref_handles.append(self.server.gui.add_markdown(spec.get("note", "Rank 1 is tried first. The arm sets the default.")))
            for key, _ in spec["branches"]:
                handle = self.server.gui.add_number(labels[key], initial_value=self._pref_order.index(key) + 1, min=1, max=n, step=1)
                handle.on_update(lambda _, k=key: self._rank_changed(k))
                self._pref_numbers[key] = handle
                self._pref_handles.append(handle)
            secondary = spec.get("secondary")
            if secondary:
                name, default, hint = secondary
                self._pref_secondary = self.server.gui.add_checkbox(name, bool(default), hint=hint or None)
                self._pref_secondary.on_update(lambda _: self._solve_selected())
                self._pref_handles.append(self._pref_secondary)

    def _rank_changed(self, key: str) -> None:
        if self._syncing:
            return
        n = len(self._pref_order)
        rank = max(1, min(n, int(round(float(self._pref_numbers[key].value)))))
        order = [k for k in self._pref_order if k != key]
        order.insert(rank - 1, key)
        self._pref_order = order
        self._syncing = True
        try:
            for k, handle in self._pref_numbers.items():
                if int(handle.value) != order.index(k) + 1:
                    handle.value = order.index(k) + 1
        finally:
            self._syncing = False
        self._solve_selected()

    def preference(self) -> dict:
        """{"ranks": {branch key: rank}, "secondary": bool} - what the editor shows."""

        out = {"ranks": {k: self._pref_order.index(k) + 1 for k in self._pref_order}}
        if self._pref_secondary is not None:
            out["secondary"] = bool(self._pref_secondary.value)
        return out

    def options(self) -> dict:
        return {name: bool(handle.value) for name, handle in self._toggles.items()}

    def _draw_scene(self) -> None:
        s = self.server.scene
        sc = self.scene
        for name in list(self._part_handles):
            for handle in self._part_handles.pop(name):
                handle.remove()
        self._part_colour.clear()
        if sc.surface is not None and len(sc.surface) >= 3:
            poly = np.asarray(sc.surface, float)
            faces = np.array([(0, k, k + 1) for k in range(1, len(poly) - 1)], np.uint32)
            self._layers["surface"] = [s.add_mesh_simple("/scene/surface", poly.astype(np.float32), faces, color=BELT, opacity=0.55,
                                                         side="double", visible=self.h_belt.value)]
        if sc.cloud_xyz is not None and len(sc.cloud_xyz):
            colors = sc.cloud_rgb if sc.cloud_rgb is not None else np.tile(np.array(MUTED, np.uint8), (len(sc.cloud_xyz), 1))
            self._layers["cloud"] = [s.add_point_cloud("/scene/cloud", np.asarray(sc.cloud_xyz, np.float32), np.asarray(colors, np.uint8),
                                                       point_size=0.0018, point_shape="square", visible=self.h_cloud.value)]
        self._layers["keepout"] = []
        for k, box in enumerate(sc.keepouts):
            self._layers["keepout"].append(s.add_box(f"/scene/keepout_{k}", color=KEEP_OUT, dimensions=tuple(map(float, box.size)),
                                                     position=tuple(map(float, box.center)), wxyz=tuple(map(float, box.wxyz)), opacity=0.22,
                                                     visible=self.h_keep.value))
        self._layers["band"] = []
        for k, (label, line) in enumerate(sc.bands):
            pts = np.asarray(line, np.float32)
            seg = np.stack([pts, np.roll(pts, -1, axis=0)], axis=1)
            handle = s.add_line_segments(f"/scene/band_{k}", seg, np.array(BAND, np.uint8), thickness=0.0025, visible=self.h_band.value)
            s.add_label(f"/scene/band_{k}/label", label, position=tuple(map(float, pts[0])))  # the line's child: hides with it
            self._layers["band"].append(handle)
        for name, verts, faces in sc.parts:
            # WHY two smooth-shaded copies, grey and red (Zach, 2026-12-01: "I don't like seeing like the triangles please just use the
            # normal pretty view"): a GLB with crease-aware vertex normals (smooth_part), and a failing link only swaps which copy shows
            self._part_handles[name] = (self._add_part(f"/arm/{name}", verts, faces, ARM), self._add_part(f"/arm_bad/{name}", verts, faces, PROBLEM))
        self._pose_parts(sc.rest_poses, set(), dim=True)
        if self.viewer is not None and sc.surface is not None:
            lo, hi = np.min(sc.surface, axis=0), np.max(sc.surface, axis=0)
            try:
                # the belt and what stands on it, the arm's lower links in view: from the front, above
                self.viewer.camera.fit_home(tuple(lo), tuple(hi + np.array((0.0, 0.0, 0.22))), direction=(0.25, -1.0, 0.95), margin=1.3)
                self.viewer.camera.home()
            except Exception:  # noqa: BLE001 - camera framing is cosmetic
                pass

    def _add_part(self, name: str, verts, faces, colour):
        mesh = smooth_part(verts, faces, colour)
        if mesh is None:  # no trimesh: the plain mesh, shaded by the viewer
            return self.server.scene.add_mesh_simple(name, np.asarray(verts, np.float32), np.asarray(faces, np.uint32), color=colour,
                                                     side="double", visible=False)
        return self.server.scene.add_mesh_trimesh(name, mesh, visible=False)

    def _set_visible(self, layer: str, visible: bool) -> None:
        for handle in self._layers.get(layer, []):
            handle.visible = visible

    # ================================================================== proposals
    def _draw_proposals(self) -> None:
        s = self.server.scene
        for h in self._proposal_handles:
            h.remove()
        self._proposal_handles = []
        shown = visible_proposals(self.proposals, self.h_all.value)
        if self.selected is not None and all(p.key != self.selected.key for p in shown):
            shown.append(self.selected)
        for k, p in enumerate(shown):
            is_selected = self.selected is not None and p.key == self.selected.key
            if is_selected:
                p = self.selected  # its retargeted sections (the slider's opening, the gizmo's target)
            for role, colour in (("hand", HAND), ("fixed", FIXED_JAW), ("moving", MOVING_JAW)):
                seg = p.sections.get(role)
                if seg is None or not len(seg):
                    continue
                self._proposal_handles.append(s.add_line_segments(
                    f"/grasps/{k}/{role}", np.asarray(seg, np.float32), np.array(colour if not is_selected or role != "hand" else SELECTED, np.uint8),
                    thickness=0.0012 if role == "hand" else 0.0018))
            dot = FINE if p.ok else (PROBLEM if p.ok is False else UNKNOWN)
            handle = s.add_icosphere(f"/grasps/{k}/pick", radius=0.009 if is_selected else 0.007, color=SELECTED if is_selected else dot,
                                     position=tuple(map(float, np.asarray(p.target)[:3, 3])))
            handle.on_click(lambda _event, key=p.key: self._clicked(key))
            self._proposal_handles.append(handle)
            if is_selected:
                self._proposal_handles.append(s.add_label(f"/grasps/{k}/label", f"{p.object_id} #{p.rank + 1}",
                                                          position=tuple(map(float, np.asarray(p.target)[:3, 3] + np.array((0, 0, 0.03))))))
        self._syncing = True
        try:
            options = proposal_choices(self.proposals) or ("(none)",)
            if tuple(self.h_grasp.options) != tuple(options):
                self.h_grasp.options = options
            if self.selected is not None:
                k = next((i for i, q in enumerate(self.proposals) if q.key == self.selected.key), None)
                if k is not None and self.h_grasp.value != options[k]:
                    self.h_grasp.value = options[k]
        finally:
            self._syncing = False

    def _clicked(self, key: str) -> None:
        p = next((q for q in self.proposals if q.key == key), None)
        if p is not None:
            self.select(p, wait=False)

    def _grasp_from_dropdown(self) -> None:
        if self._syncing:
            return
        options = proposal_choices(self.proposals)
        if self.h_grasp.value in options:
            p = self.proposals[options.index(self.h_grasp.value)]
            if self.selected is None or p.key != self.selected.key:
                self.select(p, wait=False)

    def select(self, proposal: GraspProposal, *, wait: bool = True) -> None:
        """Select a grasp (what a click on its claw does) and solve it at the slider's opening."""

        look, opening = self.look, float(self.h_open.value)

        def job():
            self._status(f"Solving {html.escape(proposal.object_id)} #{proposal.rank + 1}…")
            retargeted = self.source.retarget(look, proposal, opening)
            with self.lock:
                self.selected = retargeted
            self._draw_proposals()
            self._place_gizmo()
            self._solve(retargeted, opening)

        thread = self._run("select", job)
        if wait:
            thread.join()

    def _opening_moved(self) -> None:
        """Debounced (Zach, 2026-12-02: "add a debounce timer to opening slider ... add the debounced target so its not moving
        constantly"): the solve runs once the slider has rested OPENING_DEBOUNCE_S, so the arm moves once per settled value."""

        with self.lock:
            self._open_due = time.monotonic() + OPENING_DEBOUNCE_S
            if self._open_waiter is None:
                self._busy += 1  # WHY: a pending debounced solve is work in flight - wait_idle() waits for it
                self._open_waiter = threading.Thread(target=self._open_wait, name="opening-debounce", daemon=True)
                self._open_waiter.start()

    def _open_wait(self) -> None:
        """One waiter per drag: sleeps until the slider has rested OPENING_DEBOUNCE_S since its last move, then solves once."""

        try:
            while True:
                with self.lock:
                    left = self._open_due - time.monotonic()
                    if left <= 0:
                        self._open_waiter = None
                        break
                time.sleep(min(left, 0.05))
            self._opening_settled()
        finally:
            with self.lock:
                self._busy -= 1

    def _opening_settled(self) -> None:
        if self.selected is None or self.look is None:
            return
        p = self.source.retarget(self.look, self.selected, float(self.h_open.value), self.selected.target)
        with self.lock:
            self.selected = p
        self._draw_proposals()
        self._solve_selected()  # live (the newest solve's answer is the one shown); counted busy before the waiter ends

    def _solve_selected(self, wait: bool = False) -> None:
        if self.selected is None:
            return
        p, opening = self.selected, float(self.h_open.value)
        thread = self._run("solve", lambda: self._solve(p, opening))
        if wait:
            thread.join()

    def _solve(self, proposal: GraspProposal, opening: float) -> None:
        # WHY a sequence number: two solves can run at once (a toggle fires one, a click another); only the newest one's answer is shown
        with self.lock:
            self._solve_seq += 1
            seq = self._solve_seq
        t0 = time.monotonic()
        kwargs = {"raw": True} if self.h_raw.value else {}
        if self._toggles:
            kwargs["options"] = self.options()
        if self._masks:
            kwargs["mask"] = self.masks()
        if self._pref_handles:
            kwargs["preference"] = self.preference()
        solutions = self.source.solve(self.look, proposal, opening, **kwargs)
        with self.lock:
            if seq != self._solve_seq:
                return  # a newer solve started meanwhile: its answer is the one to show
            previous = self.solutions[self.index].label if self.solutions and self.index < len(self.solutions) else None
            self.solutions = list(solutions)
            shown = (masked(self.solutions, self.masks()) if self._masks else []) or list(range(len(self.solutions)))
            same = next((k for k in shown if self.solutions[k].label == previous), None)  # a live re-solve keeps the branch on screen
            first = next((k for k in shown if self.solutions[k].ok), None)
            if first is None:
                first = next((k for k in shown if self.solutions[k].preferred), shown[0] if shown else 0)
            self.index = same if same is not None else first
        ok = sum(s.ok for s in self.solutions)
        self.h_count.content = (f"**{ok} of {len(self.solutions)}** solutions pass every check "
                                f"({1e3 * (time.monotonic() - t0):.0f} ms)  \n{self.scene.count_md if self.scene else ''}")
        self._refresh_shown()
        self._status(f"{html.escape(proposal.object_id)} #{proposal.rank + 1} · {ok}/{len(self.solutions)} pass · "
                     f"{opening:.1f} mm")

    # ================================================================== solutions
    def step(self, delta: int) -> None:
        """Prev / Next through the SHOWN solutions (the branch masks)."""

        shown = self._shown or list(range(len(self.solutions)))
        if not shown:
            return
        at = shown.index(self.index) if self.index in shown else -1 if delta > 0 else 0
        self.show(shown[(at + delta) % len(shown)])

    def show(self, index: int) -> None:
        with self.lock:
            self.index = int(index) % len(self.solutions)
        self._draw_solution()

    def _solution_from_dropdown(self) -> None:
        if self._syncing:
            return
        options = solution_choices(self.solutions, self._shown)
        if self.h_solution.value in options:
            k = self._shown[options.index(self.h_solution.value)]
            if k != self.index:
                self.show(k)

    def _draw_solution(self) -> None:
        # WHY one at a time: a toggle's solve and a click's solve finish on two threads, and each clears then redraws the same handles
        with self._draw_lock:
            self._draw_solution_locked()

    def _draw_solution_locked(self) -> None:
        if not self.solutions:
            return
        s = self.solutions[self.index]
        if self.index in self._shown:
            label = solution_choices(self.solutions, [self.index])[0]
            if self.h_solution.value != label:
                self._syncing = True
                try:
                    self.h_solution.value = label
                finally:
                    self._syncing = False
        if s.part_poses:
            self._pose_parts(s.part_poses, set(s.bad_parts))
        self._draw_markers(s)
        if s.ok:
            verdict = "**✓ passes every check**"
        elif not s.reached:
            verdict = f"**✗ unreached** — {html.escape(s.note)}" if s.note else "**✗ unreached**"
        else:
            verdict = "**✗ fails:** " + "; ".join(html.escape(c.title or c.name) for c in s.failed)
        joints = " · ".join(f"{k} {v:+.1f}°" for k, v in s.joints_deg.items())
        self.h_verdict.content = f"{verdict}  \n{html.escape(s.label)}" + (f"  \n`{joints}`" if joints else "") + \
            ("  \n*the planner's own branch*" if s.preferred else "")
        self.h_checks.content = checks_html(s)
        self._check_handles = [self.h_checks]

    def _draw_markers(self, s: PickSolution) -> None:
        """The solution's 6-DOF frames (Zach: "use transforms that show the 6 dof pose of these different things ... a key thing is the
        grasp pose"): RGB axes = x, y, z, each labelled; the first (the grasp pose) drawn larger."""

        for h in self._marker_handles:
            h.remove()
        self._marker_handles = []
        if not self.h_frames.value:
            return
        for k, (label, T) in enumerate(s.frames):
            T = np.asarray(T, float)
            handle = self.server.scene.add_frame(f"/frames/{k}", axes_length=0.08 if k == 0 else 0.06, axes_radius=0.003 if k == 0 else 0.002,
                                                 origin_radius=0.005 if k == 0 else 0.0035, position=tuple(map(float, T[:3, 3])),
                                                 wxyz=tuple(map(float, _wxyz(T[:3, :3]))))
            # the label in WORLD space, stacked straight up from the frame (the two mounts sit ~20 mm apart, the grasp pose under the
            # object's label: labels riding the frames' own axes overlapped), joined to it by a thin leader
            top = T[:3, 3] + np.array((0.0, 0.0, 0.05 + 0.035 * k))
            self._marker_handles.append(self.server.scene.add_label(f"/frame_labels/{k}", label, position=tuple(map(float, top))))
            self._marker_handles.append(self.server.scene.add_line_segments(
                f"/frame_labels/{k}_leader", np.array([[T[:3, 3], top]], np.float32), np.array((150, 156, 166), np.uint8), thickness=0.0008))
            self._marker_handles.append(handle)

    def _pose_parts(self, poses: dict[str, np.ndarray], bad: set[str], dim: bool = False) -> None:
        for name, (grey, red) in list(self._part_handles.items()):
            T = poses.get(name)
            if T is None:
                grey.visible = red.visible = False
                continue
            T = np.asarray(T, float)
            position, wxyz = tuple(map(float, T[:3, 3])), tuple(map(float, _wxyz(T[:3, :3])))
            for handle in (grey, red):
                handle.position, handle.wxyz = position, wxyz
            arm = bool(self.h_arm.value)
            grey.visible, red.visible = arm and name not in bad, arm and name in bad
            self._part_colour[name] = PROBLEM if name in bad else ARM

    # ================================================================== gizmo
    def _toggle_gizmo(self) -> None:
        if not self.h_drag.value:
            if self._gizmo is not None:
                self._gizmo.remove()
                self._gizmo = None
            return
        self._place_gizmo()

    def _place_gizmo(self) -> None:
        if not self.h_drag.value or self.selected is None:
            return
        T = np.asarray(self.selected.target, float)
        if self._gizmo is None:
            self._gizmo = self.server.scene.add_transform_controls("/gizmo", scale=0.08, disable_sliders=True,
                                                                   position=tuple(map(float, T[:3, 3])), wxyz=tuple(map(float, _wxyz(T[:3, :3]))))
            self._gizmo.on_update(lambda _: self._gizmo_moved())
        else:
            self._gizmo.position = tuple(map(float, T[:3, 3]))
            self._gizmo.wxyz = tuple(map(float, _wxyz(T[:3, :3])))

    def _gizmo_moved(self) -> None:
        if self._gizmo_timer is not None:
            self._gizmo_timer.cancel()
        self._gizmo_timer = threading.Timer(0.35, self._gizmo_settled)  # re-solve where the drag stops, not at every frame
        self._gizmo_timer.start()

    def _gizmo_settled(self) -> None:
        if self._gizmo is None or self.selected is None:
            return
        from robot_msgs.geometry.rotations import matrix_from_quat, wxyz_to_xyzw

        T = np.eye(4)
        T[:3, :3] = matrix_from_quat(wxyz_to_xyzw(np.asarray(self._gizmo.wxyz, float)))
        T[:3, 3] = np.asarray(self._gizmo.position, float)
        p = self.source.retarget(self.look, self.selected, float(self.h_open.value), T)
        with self.lock:
            self.selected = p
        self._draw_proposals()
        self._solve_selected()

    # ================================================================== reach map
    def _reach_job(self, look: str, opening: float, generation: int) -> None:
        def job():
            self.h_reach_md.content = "computing…"
            r = self.source.reach(look, opening, lambda text: setattr(self.h_reach_md, "content", html.escape(text)))
            if generation != self._generation:
                return
            self.reach_slice = r
            self._draw_reach()

        self._run("reach", job)

    def _reach_toggled(self) -> None:
        if self.h_reach_show.value and self.reach_slice is None and self.look is not None:
            self._start_reach()
        else:
            self._draw_reach()

    def _start_reach(self) -> None:
        if self.look is not None:
            self._reach_job(self.look, float(self.h_open.value), self._generation)

    def _draw_reach(self) -> None:
        r = self.reach_slice
        s = self.server.scene
        if r is None:
            return
        ok = np.isfinite(r.values)
        if self.h_reach_show.value and ok.any():
            colours = colormap_rgb(r.values[ok], r.vmin, r.vmax)
            s.add_point_cloud("/reach/ok", np.asarray(r.points[ok], np.float32), colours, point_size=0.85 * r.cell_m, point_shape="square")
        else:
            s.add_point_cloud("/reach/ok", np.zeros((1, 3), np.float32), np.zeros((1, 3), np.uint8), point_size=0.0001, visible=False)
        if self.h_reach_show.value and (~ok).any():
            s.add_point_cloud("/reach/no", np.asarray(r.points[~ok], np.float32), np.array(MUTED, np.uint8), point_size=0.25 * r.cell_m,
                              point_shape="circle")
        else:
            s.add_point_cloud("/reach/no", np.zeros((1, 3), np.float32), np.zeros((1, 3), np.uint8), point_size=0.0001, visible=False)
        lo = colormap_rgb(np.array([r.vmin]), r.vmin, r.vmax)[0]
        hi = colormap_rgb(np.array([r.vmax]), r.vmin, r.vmax)[0]
        swatch = lambda c: f"<span style='display:inline-block;width:10px;height:10px;background:rgb({c[0]},{c[1]},{c[2]})'></span>"  # noqa: E731
        self.h_reach_md.content = (f"{html.escape(r.label)}: {swatch(lo)} {r.vmin:g} → {swatch(hi)} {r.vmax:g} {html.escape(r.unit)}; "
                                   f"small grey dots: no grasp reaches. {int(ok.sum())} of {len(ok)} cells reachable.  \n{html.escape(r.note)}")

    # ================================================================== lifecycle
    def run(self, block: bool = True) -> PickViewer:
        if self.viewer is not None:
            self.viewer.print_ready()
        else:
            print(f"READY {self.url}", flush=True)
        if not block:
            return self
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            self.stop()
        return self

    def stop(self) -> None:
        if self.viewer is not None:
            self.viewer.stop()
        else:
            self.server.stop()


def cli(factory: Callable[[], PickSource], argv=None, prog: str = "pick IK debugger") -> int:
    ap = argparse.ArgumentParser(prog=prog, description="The pick IK debugger (robot_reach.pick_viewer)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0, help="0: a free port (printed on the READY line)")
    ap.add_argument("--look", help="the look to open first (default: the source's first)")
    a = ap.parse_args(argv)
    PickViewer(factory(), host=a.host, port=a.port, look=a.look).run()
    return 0
