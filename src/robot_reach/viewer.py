"""The viser viewer: look at a ReachResult, click a point, step through its IK solutions, and ask
new questions (a box, a point of interest) in place.

What Zach asked for (2026-11-19 daily note), and where it is:

- "see the entire xyz extent of the arm (we show those as points)" -> Workspace: voxels (clickable)
  plus the raw FK cloud.
- "the number of wrist DOFs you can achieve at each of those points you indicate with color" ->
  Colour by "workspace": reachable, top-down (any yaw), hemisphere, dexterous.
- "put the arm at those points you can click through the different solutions" -> click a voxel,
  then the Solution slider / Prev / Next walk every (orientation, IK solution) that works there.
- "blobs ... may not account for holes" -> Blob: the voxel boundary surface (keeps holes).
- "a table-like workspace sampled at higher fidelity" + "draw the boxes and/or drop points of
  interest and it could calculate it there" -> Ask here: a box gizmo + Compute box, and Drop POI,
  the box's own frame giving the approach for top-down / hemisphere.
- Joint space: the 2R pictures, the joint line and the joint-range bars in the side panel, plus Jog
  sliders that pose the arm and say which code that posture gets.

2026-11-23 feedback (PROJECT - BAM Reach, "Feedback on this reach viewer"):

- Deselect: Esc, a click on empty space, or Clear; the arm then hides (unless "Arm when nothing is
  selected" is on).
- Every joint name carries its chain index, "shoulder_lift_joint (J2)".
- A sweep picture says how it was made, and its other joints' ranges can be narrowed and recomputed.
- Selected point / Ask here state their angular resolution (tilt rings, roll step, counts).
- Workspace: Show has "All" (every sampled grid point) and follows Colour by; colour by consistency.
- The FK cloud explains itself.
- Robot model: URDF visual / collision meshes, a Show switch, opacity, and the parts in contact red.

2026-11-23 feedback, round 2 (Daily Note, "Feedback on Robot Reach"):

- Workspace levels by name (reachable, top-down, hemisphere, dexterous), never "3+ DOF".
- A settings card (F2): what the map was computed with; edit, Compute workspace, Reset.
- Colour by: heat maps through a perceptual colormap (viridis default; magma, plasma, inferno, cividis;
  reverse), good/bad views a traffic light; the legend is a list (E4): swatch, label, count, click to hide.
- IK configurations (A1): one row per question, toggles, at least one answer each; filters the stepper
  and the map counts. "IK solution", never "branch", in anything a person reads.
- Joint ranges: one histogram per joint (B2).
- Ask here (C2): the box moves AND rotates in the 3-D view (viser's transform gizmo); its Z is the approach
  axis; the angle range and steps are fields, with the Python line that runs.
- Robot model: show / hide the skeleton.

2026-12-06 feedback (PROJECT - BAM Reach, "the reach viewer"), lane C:

- Panel order matches the pipeline: **Points** (generators, voxel step per axis, orientations, down direction: the fields
  ARE the `ReachConfig`, Compute runs `analyze`, the Python is shown; the named point sets; the box gizmo adds a box set or
  a point via `with_points`) -> **Workspace** (only how the answer is shown) -> ... -> **Sampling** (send the arm to checked
  poses through `ReachableWorkspace` regions, optionally inside the box). "Ask here" is folded into Points and Sampling.
- Selected point: two steppers. **Step orientation** keeps the IK configuration and walks the orientations it works at
  ("3/16"); **Step IK solution** keeps the orientation and walks every IK solution there ("2/8"), rejected ones too, each
  with its stored reason (robot_msgs IKFailure name + plain words), drawn as a red ghost when the solver returns joints.
- Jog: a tool dragger (viser transform control on the tool: IK follows, nearest working solution) and a stepper over every
  IK solution at the tool pose.
- Workspace: colour by **failure reason** (the reach map hidden, a legend row per reason to toggle, a failure palette where
  no reason is near-white) and **Holes only** (enclosed failing points: per layer, or 3-D voids).
- Joint maps linked to the 3-D view: the arm's (q_i, q_j) is ringed on the picture; a click on the picture poses the arm
  there and marks its tool point.

House style (viser-3d-viewer): loopback, no logo, Fusion ViewCube, panel docked right, READY line.
"""

from __future__ import annotations

import json
import threading
import time

import numpy as np

from .blobs import voxel_surface
from .codes import (
    CODE_COLORS,
    CODE_LABELS,
    COLORMAPS,
    DEFAULT_COLORMAP,
    LEVEL_MEANINGS,
    LEVEL_NAMES,
    TRAFFIC,
    Code,
    code_rgb,
    is_collision,
    swatch_html,
)
from .config import ReachConfig
from .failures import (
    CLOSEST_FIRST,
    FAILING,
    FAILURE_COLORS,
    RULES,
    dominant_failure,
    failing_points,
    failure_rgb,
    reason_text,
)
from .generators import frames as _gen_frames
from .generators import points as _gen_points
from .holes import find_holes
from .joint_space import joint_label, joint_labels, joint_map, ranges_of
from .orientations import OrientationSet
from .overlay import COLOR_BY, CUBE_F, CUBE_V, ReachOverlay, color_mode
from .points import check_name
from .reach import checked_inverse
from .sampling import Box
from .viewer_state import (
    GENERATORS,
    MapFrame,
    PointAnswers,
    PointsFields,
    closest_working,
    config_python,
    mark,
    parse_pair,
    step_index,
    step_label,
)

GRID_SHAPE_CHOICES = GENERATORS[:5]  # kept for callers of the old name


def _wxyz(R: np.ndarray) -> np.ndarray:
    from robot_msgs.geometry.rotations import quat_from_matrix, xyzw_to_wxyz

    return xyzw_to_wxyz(quat_from_matrix(R))


def _dur(seconds: float) -> str:
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.1f} s"


def _deg(q) -> str:
    return ", ".join(f"{v:+.1f}" for v in np.rad2deg(np.asarray(q, float)))


def rpy_matrix(rpy_deg) -> np.ndarray:
    """Roll, pitch, yaw (deg) -> 3x3, R = Rz(yaw) Ry(pitch) Rx(roll) (the URDF convention): robot_msgs'
    `euler_to_matrix`, which takes radians (bit-identical to the copy that lived here)."""
    from robot_msgs.geometry.rotations import euler_to_matrix

    return euler_to_matrix(*np.deg2rad(np.asarray(rpy_deg, float)))


def matrix_rpy(R) -> np.ndarray:
    """3x3 -> roll, pitch, yaw (deg), the inverse of `rpy_matrix` (pitch in [-90, 90])."""
    R = np.asarray(R, float)
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-9:
        roll, yaw = np.arctan2(R[2, 1], R[2, 2]), np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put it all in yaw
        roll, yaw = 0.0, np.arctan2(-R[0, 1], R[1, 1])
    return np.rad2deg([roll, pitch, yaw])


def wxyz_matrix(wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(wxyz, float) / max(np.linalg.norm(wxyz), 1e-12)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_orientations(R_box, max_tilt_deg: float, tilt_step_deg: float, roll_step_deg: float) -> OrientationSet:
    """The orientation set an Ask-here box asks: its approach is the box's -Z (straight down when the box
    is level: box +Z is the workspace's up), tilted out to `max_tilt_deg` in `tilt_step_deg` rings, rolled
    every `roll_step_deg`."""
    approach = -np.asarray(R_box, float)[:, 2]
    n_rolls = max(1, int(round(360.0 / max(roll_step_deg, 1e-6))))
    return OrientationSet.sample(approach=tuple(approach), tilt_step_deg=max(float(tilt_step_deg), 1.0), n_rolls=n_rolls,
                                 max_tilt_deg=float(np.clip(max_tilt_deg, 0.0, 180.0)))


def box_positions(center, size, rpy_deg, step) -> np.ndarray:
    """An Ask-here box's grid: `Box.grid` in the box's own frame, rotated by `rpy_deg` and moved to `center`."""
    local = _gen_points.box_lattice(tuple(float(v) for v in size), step)
    return _gen_points.posed(local, _gen_frames.pose(rpy_matrix(rpy_deg), np.asarray(center, float)))


def toggle_choice(selected: set[int], option: int, n_options: int) -> set[int]:
    """One press on an IK-configuration toggle. Each question keeps at least one answer (Zach, 2026-11-23:
    "please make the buttons toggable though if I press front then back should light up. so each
    configuration always has at least 1 and at most 2"): pressing an unlit answer lights it; pressing a lit
    one turns it off, and when it was the only one lit the other answer lights instead."""
    selected = set(selected)
    if option not in selected:
        return selected | {option}
    if len(selected) > 1:
        return selected - {option}
    if n_options == 2:
        return {1 - option}
    return selected


CHIP_ON, CHIP_OFF = "✓ ", "○ "


def chip_labels(options, selected) -> tuple[str, ...]:
    return tuple((CHIP_ON if i in selected else CHIP_OFF) + o for i, o in enumerate(options))


def _deg_labelled(q) -> str:
    """``J1 +10.0° · J2 -45.0° · ...``"""
    return " · ".join(f"J{i + 1} {v:+.1f}°" for i, v in enumerate(np.rad2deg(np.asarray(q, float))))


CLEAR_LABEL = "Clear"
# WHY a key listener that clicks the Clear button: viser sends no key events to Python, and a click is
# the one client->server path every viser version has. Replayed to every client that joins.
ESCAPE_JS = """(() => {
  if (window.__robotReachEscape) return;
  window.__robotReachEscape = true;
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    const t = e.target;
    if (t && (t.tagName === 'TEXTAREA' || (t.tagName === 'INPUT' && t.type === 'text'))) return;
    const b = [...document.querySelectorAll('button')].find((b) => b.textContent.trim() === '%s');
    if (b) b.click();
  });
})();""" % CLEAR_LABEL

# WHY CSS from a script: viser buttons and checkbox labels have no colour per option. This lights the
# IK-configuration chips ("✓ front" filled, "○ back" outlined) and draws each legend row's swatch and count
# bar from `window.__rrLegend` ({label text: {rgb, frac}}), re-applied on every DOM change. Only inline
# styles are touched (no nodes added), so React's re-renders stay safe. Without it, the ✓/○ marks and
# the counts in the labels still say everything.
DECORATE_JS = """(() => {
  if (window.__rrDecor) return;
  window.__rrDecor = true;
  const apply = () => {
    document.querySelectorAll('button').forEach((b) => {
      const t = (b.textContent || '').trim();
      if (t.startsWith('\u2713 ')) {
        b.style.background = '#228be6'; b.style.color = '#fff'; b.style.border = '1px solid #228be6';
      } else if (t.startsWith('\u25cb ')) {
        // WHY Mantine's own variables: they follow viser's live light/dark scheme (was a fixed white chip).
        b.style.background = 'var(--mantine-color-body)'; b.style.color = 'var(--mantine-color-text)'; b.style.border = '1px solid var(--mantine-color-default-border)';
      }
    });
    document.querySelectorAll('img').forEach((im) => { if (!im.closest('canvas')) im.style.cursor = 'crosshair'; });
    const legend = window.__rrLegend || {};
    document.querySelectorAll('label').forEach((el) => {
      const t = (el.textContent || '').trim();  // viser puts <wbr> after hyphens: read the text, not a leaf
      if (!t || !(t in legend)) return;
      const row = legend[t];
      const c = 'rgb(' + row.rgb.join(',') + ')';
      const pct = Math.round(100 * row.frac);
      el.style.borderLeft = '12px solid ' + c;
      el.style.paddingLeft = '6px';
      el.style.background = 'linear-gradient(to right, rgba(' + row.rgb.join(',') + ',0.22) ' + pct + '%, transparent ' + pct + '%)';
    });
  };
  window.__rrApply = apply;
  new MutationObserver(() => apply()).observe(document.body, {subtree: true, childList: true, characterData: true});
  apply();
})();"""

# WHY a click listener that types into a text field: viser's GUI image sends no clicks to Python, but a typed value
# does. A click on the joint-map picture is turned into the two joint angles (from `window.__rrMapFrame`, where the
# axes sit in the picture: viewer_state.MapFrame) and written into the "Pick on map" field, which poses the arm.
# Without the house shim the field still takes typed angles.
MAP_CLICK_JS = r"""(() => {
  if (window.__rrMapClick) return;
  window.__rrMapClick = true;
  document.addEventListener('click', (e) => {
    const img = e.target;
    const f = window.__rrMapFrame;
    if (!f || !img || img.tagName !== 'IMG') return;
    const r = img.getBoundingClientRect();
    const col = (e.clientX - r.left) / r.width * f.width, row = (e.clientY - r.top) / r.height * f.height;
    const ax = (col - f.x_px[0]) / (f.x_px[1] - f.x_px[0]), ay = (f.y_px[1] - row) / (f.y_px[1] - f.y_px[0]);
    if (ax < -0.01 || ax > 1.01 || ay < -0.01 || ay > 1.01) return;
    const a = f.x_deg[0] + Math.min(1, Math.max(0, ax)) * (f.x_deg[1] - f.x_deg[0]);
    const b = f.y_deg[0] + Math.min(1, Math.max(0, ay)) * (f.y_deg[1] - f.y_deg[0]);
    // WHY via the row, not label[for]: viser 1.1.1's text input does not carry the id its label points at
    const pickLabel = [...document.querySelectorAll('label')].find((l) => (l.textContent || '').trim().startsWith('Pick on map'));
    const pickRow = pickLabel && pickLabel.closest('.mantine-Flex-root');
    const pickInput = pickRow && pickRow.querySelector('input');
    if (!pickInput) return;
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(pickInput, a.toFixed(1) + ', ' + b.toFixed(1));
    pickInput.dispatchEvent(new Event('input', {bubbles: true}));
    pickInput.dispatchEvent(new Event('change', {bubbles: true}));
    pickInput.dispatchEvent(new Event('blur', {bubbles: true}));
  });
})();"""

MODEL_SHOWS = ("visual", "collision", "both", "none")
COLLISION_MESH_RGB = (240, 170, 70)  # a collision mesh that is not in contact: amber, see-through by default


# ================================================================== pure helpers (tested)
def ray_hits_boxes(origin, direction, centers: np.ndarray, half) -> np.ndarray:
    """(N,) bool: does the ray hit each axis-aligned box (centre, half size)? Slab test, t >= 0."""
    o, d = np.asarray(origin, float), np.asarray(direction, float)
    centers = np.asarray(centers, float).reshape(-1, 3)
    half = np.broadcast_to(np.asarray(half, float), centers.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
        t1, t2 = (centers - half - o) * inv, (centers + half - o) * inv
    t_near = np.max(np.minimum(t1, t2), axis=1)
    t_far = np.min(np.maximum(t1, t2), axis=1)
    return (t_far >= np.maximum(t_near, 0.0))


def ray_near_points(origin, direction, points: np.ndarray, radius: float) -> bool:
    """True when any point lies within `radius` of the ray (in front of its origin)."""
    points = np.asarray(points, float).reshape(-1, 3)
    points = points[np.all(np.isfinite(points), axis=1)]
    if not len(points):
        return False
    o = np.asarray(origin, float)
    d = np.asarray(direction, float) / max(np.linalg.norm(direction), 1e-12)
    rel = points - o
    t = np.clip(rel @ d, 0.0, None)
    return bool(np.any(np.linalg.norm(rel - t[:, None] * d, axis=1) <= radius))


def floor_contacts(points: np.ndarray, floor_z: float | None) -> np.ndarray:
    """(K,) bool: the skeleton points the floor check flags, exactly as `Arm.collides` tests them
    (every point but the fixed base, strictly below the floor)."""
    points = np.asarray(points, float)
    out = np.zeros(len(points), bool)
    if floor_z is not None and len(points) > 1:
        out[1:] = points[1:, 2] < floor_z - 1e-9
    return out


def contact_parts(arm, q, floor_z: float | None) -> set[str]:
    """Link names in contact at q: for each skeleton point the floor check flags, the link at that point
    and the link whose segment ends there (the body that reached under the floor). Needs the skeleton
    points to be the arm's links in order (`arm.meta["links"]`, as a URDF arm records them); else empty."""
    pts = arm.chain(np.asarray(q, float)[None])[0]
    hit = floor_contacts(pts, floor_z)
    links = list(arm.meta.get("links") or [])
    if len(links) != len(pts):
        return set()
    return {links[j] for k in np.nonzero(hit)[0] for j in (k - 1, k) if j >= 0}


def mesh_role(mesh) -> str:
    """'visual' (drawn only), 'collision' (measured only) or 'both' (one mesh serves both)."""
    if mesh.draw and mesh.measure:
        return "both"
    return "visual" if mesh.draw else "collision"


def model_shows(meshes) -> tuple[str, ...]:
    """The robot-model Show choices this arm's meshes support."""
    roles = {mesh_role(m) for m in meshes if m.faces is not None}
    if not roles:
        return ("none",)
    if roles == {"both"}:
        return ("visual", "none")
    has_visual = bool(roles & {"visual", "both"})
    has_collision = bool(roles & {"collision", "both"})
    if has_visual and has_collision:
        return MODEL_SHOWS
    return ("visual" if has_visual else "collision", "none")


def model_styles(meshes, show: str, contact: set[str]) -> list[tuple[bool, tuple[int, int, int] | None]]:
    """Per mesh: (visible, colour override or None). A part in contact always shows its collision
    geometry, red (Zach, 2026-11-23: "turn on the collision mesh automatically ... colour the parts in
    contact")."""
    red = CODE_COLORS[Code.COLLISION]
    out = []
    for m in meshes:
        role = mesh_role(m)
        touching = m.part in contact
        if role == "visual":
            visible, color = show in ("visual", "both"), None
        elif role == "collision":
            visible, color = show in ("collision", "both") or touching, red if touching else COLLISION_MESH_RGB
        else:
            visible, color = show != "none" or touching, red if touching else None
        if touching and role != "collision" and visible:
            color = red
        out.append((visible, color))
    return out


def mesh_opacity(mesh, show: str, touching: bool, slider: float) -> float | None:
    """The opacity to give a robot mesh; None = opaque.

    WHY None at full opacity, not 1.0: viser renders any mesh with an opacity set in the transparent
    pass, after the (see-through) voxels, which have already written depth, so every part inside the
    workspace cloud vanished (seen 2026-11-23: only the UR5e's wrist, outside the cloud, showed).
    WHY a collision mesh is see-through only under "both": there it wraps the visual mesh it would hide."""
    value = float(slider)
    if mesh_role(mesh) == "collision" and show == "both" and not touching:
        value *= 0.55
    return None if value >= 0.999 else value


def collision_note(arm, floor_z) -> str:
    """Where collision comes from for this arm, in words. WHY (Zach, 2026-11-23: "reach doesn't really know
    anything about collision"): collision is a code the arm's FK/IK return; the library only colours it."""
    parts = []
    if floor_z is not None:
        n = len(arm.chain(np.asarray(arm.meta.get("home", np.zeros(arm.dof)), float)[None])[0]) - 1
        parts.append(f"an optional floor at z = {floor_z:+.3f} m, tested on the skeleton's {n} moving joint points (environment collision)")
    if arm.collision is not None:
        parts.append("the arm's collision adapter (it does not say which parts touch)")
    note = ("Collision is whatever this arm's FK/IK report (self-collision, environment collision); "
            + ("these add " + " and ".join(parts) + "." if parts else "nothing else is checked here: the arm is in free space."))
    if any(mesh_role(m) != "visual" for m in arm.meshes):
        note += " The URDF collision meshes are drawn, not checked."
    return note


class _PosedBox:
    """A box zone in its own frame (centre, size, roll/pitch/yaw), for `WorkspaceRegion.inside`: the Points box after
    the gizmo tilted it (an axis-aligned `Box` cannot say that)."""

    def __init__(self, center, size, rpy_deg):
        self.center = np.asarray(center, float)
        self.size = np.asarray(size, float)
        self.rpy_deg = tuple(float(v) for v in rpy_deg)
        self.R = rpy_matrix(self.rpy_deg)

    def contains(self, p, pad: float = 1e-9):
        local = (np.atleast_2d(np.asarray(p, float)) - self.center) @ self.R
        return np.all(np.abs(local) <= self.size / 2 + pad, axis=-1)

    def __repr__(self) -> str:
        return f"PosedBox(center={tuple(np.round(self.center, 4))}, size={tuple(np.round(self.size, 4))}, rpy_deg={self.rpy_deg})"


def box_zone(center, size, rpy_deg):
    """The Points box as a sampling zone: a `Box` when it is level (it then round-trips in `region.spec()`), else a
    posed box."""
    if np.allclose(rpy_deg, 0.0, atol=1e-9):
        return Box(tuple(float(v) for v in center), tuple(float(v) for v in size))
    return _PosedBox(center, size, rpy_deg)


REGIONS = ("reachable", "top_down", "hemisphere", "dexterous")
HOLE_KINDS = ("holes per layer", "3-D voids")
HOLE_LEVELS = {"reachable": "reachable", "top-down": "four_dof", "hemisphere": "hemisphere", "dexterous": "dexterous"}
FAILURE_MODE = "failure reason"
GHOST_RGB = (220, 53, 69)
# WHY one loud colour for an enclosed "no IK solution" (docs/proposals/invalid_points p2): grey, its colour everywhere
# else, vanished inside the see-through workspace shell
HOLE_RGB = (204, 0, 153)
ORI_BUTTONS = ("◀ orientation", "orientation ▶")
IK_BUTTONS = ("◀ IK solution", "IK solution ▶", CLEAR_LABEL)
JOG_IK_BUTTONS = ("◀ solution", "solution ▶")
PICK_LABEL = "Pick on map (deg)"


class ReachViewer:
    """One viewer for one or many results (an "Arm" dropdown switches between them).

    The side panel follows the pipeline, top to bottom: Points (what is asked: positions x orientations, the
    `ReachConfig`) -> Workspace (how the answer is shown) -> IK configurations -> Selected point (two steppers) ->
    Joint space (linked to the 3-D view) -> Jog (sliders, tool dragger, IK solutions at the tool) -> Robot model ->
    Sampling (send the arm to checked poses)."""

    ROOTS = ("/env", "/fk_cloud", "/arm", "/selection", "/workspace", "/ask", "/point_sets", "/failures", "/jog")
    _jog_quiet = False  # True while the viewer moves the Jog sliders itself (their callbacks then do nothing)

    def __init__(self, results, *, host: str = "127.0.0.1", port: int = 0, title: str | None = None):
        if not isinstance(results, dict):
            results = {results.arm_info["name"]: results}
        self.results = results
        self.lock = threading.RLock()  # the arm lock: an arm's FK may keep state, and viser calls back from threads
        self.arm_lock = self.lock
        first = next(iter(results.values()))
        self._geometry(first)
        self.home_direction = np.array((0.15, -1.0, 0.35) if self.planar else (1.0, -1.0, 0.8))
        try:
            from viser_3d_viewer import Viewer, ViewerConfig

            cfg = ViewerConfig(
                host=host,
                port=port,
                title=title or ("Reach · " + " / ".join(results)),
                grid_size=4.0,
                home_target=tuple(float(c) for c in self.center),
                home_distance=max(0.6, 1.7 * self.extent),
                home_direction=(0.15, -1.0, 0.35) if self.planar else (1.0, -1.0, 0.8),
                # WHY "auto": each tab follows its reader's light/dark scheme (<html data-theme> pins it);
                # was pinned light, a white page under a dark OS (Zach, 2026-11-30: viewers switch light/dark).
                dark_mode="auto",
                # WHY large: the joint maps are clicked to pose the arm (Zach, 2026-12-06: "keep joint maps prominent");
                # at "medium" the picture was 281 px wide, 2.5 picture pixels per screen pixel
                control_width="large",
            )
            self.viewer = Viewer(cfg)
            self.server = self.viewer.server
        except ImportError:  # plain viser still works, without the house chrome
            import viser

            self.viewer = None
            self.server = viser.ViserServer(host=host, port=port)
        self.url = f"http://{host}:{self.server.get_port()}/"
        self._gui_handles: list = []
        self._install_deselect()
        if len(results) > 1:
            self.g_arm = self.server.gui.add_dropdown("Arm", tuple(results), initial_value=next(iter(results)), order=-100)
            self.g_arm.on_update(lambda _e: self.mount(self.g_arm.value, move_camera=True))
        self.mount(next(iter(results)))

    def _geometry(self, result):
        pts = result.cloud_p[np.all(np.isfinite(result.cloud_p), axis=1)]
        self.center = (pts.min(0) + pts.max(0)) / 2 if len(pts) else np.zeros(3)
        self.extent = float(np.max(np.ptp(pts, axis=0))) if len(pts) else 1.0
        self.planar = len(pts) > 0 and np.ptp(pts[:, 1]) < 1e-6
        self.step = float(result.config.get("step") or self.extent / 20)
        settings = result.config.get("settings") or {}
        self.step_xyz = tuple(float(v) for v in (settings.get("step_xyz_m") or (self.step,) * 3))

    def mount(self, name: str, move_camera: bool = False):
        """Show one result: clear the previous arm's scene nodes and panel, build this one's."""
        with self.lock:
            for root in self.ROOTS:
                try:
                    self.server.scene.remove_by_name(root)
                except Exception:
                    pass
            for h in self._gui_handles:
                try:
                    h.remove()
                except Exception:
                    pass
            self._gui_handles = []
        self.name = name
        self.result = self.results[name]
        self.reach = self.result.reach
        self.arm = self.result.arm
        self._geometry(self.result)
        self.sel_point = None
        self.sel_layer = "bubble"
        self.answers = None
        self.sel_o = None
        self.sel_at = []
        self.sel_i = 0
        self.sel_key = None
        self.sel_walk = []
        self._rejected = {}
        self.overlay = None
        self.visible_index = np.zeros(0, int)
        self.set_overlays = {}
        self._set_shown = {n: True for n in self.result.points}
        self.arm_q = None  # the posture drawn now (None = hidden)
        self.arm_ghost = False
        self.mesh_handles = []
        self.g_model = self.g_opacity = None
        self._filter_cache = {}
        self._fail_shown = np.zeros(0, int)
        self._jog_list = None
        self._jog_i = 0
        self._marked = None
        self._settings_dirty = False
        self._build_scene()
        self._build_gui()
        self._redraw_workspace()
        if self.reach is None:
            self._jog_changed()
        self._frame_camera(move=move_camera)

    def _frame_camera(self, move: bool):
        """Home frames this arm's workspace (FOV-aware, via the house camera rig); `move` also
        moves cameras already connected (an arm switch)."""
        pts = self.result.cloud_p[np.all(np.isfinite(self.result.cloud_p), axis=1)]
        if not len(pts):
            return
        lo, hi = pts.min(0), pts.max(0)
        pad = 0.05 * self.extent
        lo, hi = lo - pad, hi + pad
        if self.planar:  # give a flat workspace some depth so the fit does not divide by zero
            lo[1], hi[1] = -0.05 * self.extent, 0.05 * self.extent
        direction = (0.15, -1.0, 0.35) if self.planar else (1.0, -1.0, 0.8)
        self.home_direction = np.asarray(direction, float)
        if self.viewer is not None:
            self.viewer.camera.fit_home(tuple(lo), tuple(hi), direction=direction, margin=1.1)
            if move:
                self.viewer.camera.home()

    # ================================================================== scene
    def _build_scene(self):
        s = self.server.scene
        res = self.result
        floor = res.config.get("floor_z")
        if floor is not None:
            size = self.extent * 1.25
            s.add_box("/env/floor", color=(214, 219, 224), dimensions=(size, size, 0.004),
                      position=(float(self.center[0]), float(self.center[1]), float(floor) - 0.002), opacity=0.45)
        ok = np.all(np.isfinite(res.cloud_p), axis=1)
        sub = np.nonzero(ok)[0]
        if len(sub) > 12_000:
            sub = sub[np.linspace(0, len(sub) - 1, 12_000).astype(int)]
        self.cloud_handle = s.add_point_cloud(
            "/fk_cloud", res.cloud_p[sub].astype(np.float32), code_rgb(res.cloud_code[sub]),
            point_size=max(0.003, self.extent / 250), point_shape="circle", visible=self.reach is None,
        )
        self.arm_lines = None
        self.arm_joints = None
        self.target = s.add_frame("/selection/target", axes_length=self.extent * 0.08, axes_radius=self.extent * 0.004, visible=False)
        self.target_dot = s.add_icosphere("/selection/dot", radius=self.step * 0.35, color=(255, 196, 0), visible=False)
        self.pick_dot = s.add_icosphere("/selection/joint_pick", radius=max(self.step * 0.3, self.extent * 0.012), color=(255, 196, 0),
                                        visible=False)
        self.contact = set()
        self._build_meshes()

    def _draw_arm(self, q, color=(40, 44, 52), code: int | None = None, ghost: bool = False):
        """Pose the skeleton and the model meshes at q (None hides the arm). A colliding posture marks its contact points
        and parts red (`model_styles`). `ghost`: a REJECTED IK answer, drawn see-through red."""
        self.arm_q = None if q is None or self.arm is None else np.asarray(q, float)
        self.arm_ghost = bool(ghost) and self.arm_q is not None
        if self.arm_q is None:
            if self.arm_lines is not None:
                self.arm_lines.visible = False
                self.arm_joints.visible = False
            self._remove("/arm/contacts")
            for _i, h in self.mesh_handles:
                h.visible = False
            self._sync_dim()
            self._mark_joint_map()
            return
        q = self.arm_q
        with self.lock:
            chain = self.arm.chain(q[None])[0]
        segs = np.stack([chain[:-1], chain[1:]], axis=1)
        segs = segs[np.all(np.isfinite(segs.reshape(len(segs), -1)), axis=1)]
        s = self.server.scene
        thick = max(0.008, self.extent * 0.022) * (0.45 if self.mesh_handles and self._model_show() != "none" else 1.0)
        skeleton_on = self._skeleton_on() or ghost
        if ghost:
            color = GHOST_RGB
        self.arm_lines = s.add_line_segments("/arm/links", segs.astype(np.float32), np.array(color, np.uint8), thickness=thick,
                                             visible=skeleton_on)
        joints = chain[np.all(np.isfinite(chain), axis=1)]
        self.arm_joints = s.add_point_cloud("/arm/joints", joints.astype(np.float32),
                                            np.array(GHOST_RGB if ghost else (90, 96, 108), np.uint8),
                                            point_size=thick * 1.25, point_shape="circle", visible=skeleton_on)
        floor = self.result.config.get("floor_z")
        colliding = code is not None and bool(is_collision(code))
        hit = floor_contacts(chain, floor) if colliding else np.zeros(len(chain), bool)
        if hit.any():
            s.add_point_cloud("/arm/contacts", chain[hit].astype(np.float32), np.array(CODE_COLORS[Code.COLLISION], np.uint8),
                              point_size=max(0.02, self.extent * 0.045), point_shape="circle")
        else:
            self._remove("/arm/contacts")
        with self.lock:
            self.contact = contact_parts(self.arm, q, floor) if colliding else set()
        self._pose_meshes()
        self._sync_dim()
        self._mark_joint_map()

    def _sync_dim(self):
        """WHY: the arm sits inside the workspace, so whenever it is drawn (a selection or a Jog) the
        voxels go see-through, and back to solid when it hides."""
        if self.overlay is not None and self.overlay._dim != (self.sel_point is not None or self.arm_q is not None):
            self._redraw_workspace()

    def _remove(self, name: str):
        try:
            self.server.scene.remove_by_name(name)
        except Exception:
            pass

    def _build_meshes(self):
        """One scene mesh per `ArmMesh` with faces, created once per arm and re-posed per posture."""
        s = self.server.scene
        self.mesh_handles = []
        for i, m in enumerate(self.arm.meshes if self.arm is not None else ()):
            if m.faces is None:
                continue
            color = m.color or ((200, 203, 208) if mesh_role(m) != "collision" else COLLISION_MESH_RGB)
            h = s.add_mesh_simple(f"/arm/mesh/{i}", np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32),
                                  color=tuple(int(c) for c in color), visible=False,
                                  # WHY double-sided: CAD exports often wind faces inside out (UR's .dae
                                  # link tubes do), and a one-sided render culls those parts away.
                                  side="double")
            self.mesh_handles.append((i, h))

    def _skeleton_on(self) -> bool:
        """WHY a switch (Zach, 2026-11-23: "For the URDF you should have an option to show or hide the
        skeleton"): with meshes drawn the skeleton is a second picture of the same arm. An arm without
        meshes always shows it (it is the only drawing)."""
        h = getattr(self, "g_skeleton", None)
        return True if h is None or not self.mesh_handles else bool(h.value)

    def _model_show(self) -> str:
        return self.g_model.value if getattr(self, "g_model", None) is not None else "visual"

    def _pose_meshes(self):
        if not self.mesh_handles:
            return
        if self.arm_q is None:
            for _i, h in self.mesh_handles:
                h.visible = False
            return
        with self.lock:
            T = np.asarray(self.arm.mesh_poses(self.arm_q[None]), float)[0]
        meshes = [self.arm.meshes[i] for i, _ in self.mesh_handles]
        styles = model_styles(meshes, self._model_show(), getattr(self, "contact", set()))
        opacity = float(self.g_opacity.value) if getattr(self, "g_opacity", None) is not None else 1.0
        for (i, h), m, (visible, color) in zip(self.mesh_handles, meshes, styles):
            if not np.all(np.isfinite(T[i])):
                h.visible = False
                continue
            h.position = tuple(float(v) for v in T[i, :3, 3])
            h.wxyz = tuple(float(v) for v in _wxyz(T[i, :3, :3]))
            base = m.color or ((200, 203, 208) if mesh_role(m) != "collision" else COLLISION_MESH_RGB)
            if self.arm_ghost:  # a rejected answer: see-through red, whatever the model setting
                h.color, h.opacity = GHOST_RGB, 0.45
                h.visible = visible or mesh_role(m) == "both"
                continue
            h.color = tuple(int(c) for c in (color or base))
            h.opacity = mesh_opacity(m, self._model_show(), m.part in self.contact, opacity)
            h.visible = visible

    # ================================================================== GUI
    def _build_gui(self):
        g = self.server.gui
        res, info = self.result, self.result.arm_info
        keep = self._gui_handles.append
        self.g_header = g.add_markdown(self._header_md(), order=-90)
        keep(self.g_header)

        if self.reach is not None:
            self._build_points_panel(g)

        self.g_ws_folder = self._folder("Workspace")
        with self.g_ws_folder:
            g.add_markdown("<small>Step 2: how the answer is shown. One voxel per grid point, coloured by what works there "
                           "(or, by failure reason, why not). Click a voxel to put the arm there.</small>", order=0)
            self.g_legend = g.add_markdown("", order=60)
            if self.reach is not None:
                self._build_view_controls(g)
            self.g_cloud = g.add_checkbox("FK cloud", initial_value=self.reach is None, hint=self._cloud_help(plain=True), order=80)
            self.g_cloud_md = g.add_markdown(self._cloud_help(), order=81)
            self.g_cloud.on_update(lambda _e: setattr(self.cloud_handle, "visible", self.g_cloud.value))

        if self.reach is not None:
            self._build_config_controls(g)
            self._build_selection_controls(g)

        self._build_joint_space(g, res)

        with self._folder("Jog", expand_by_default=self.reach is None):
            g.add_markdown("<small>Pose the arm by hand: joint sliders, or drag its tool (IK follows, keeping the IK solution "
                           "nearest to where the arm is). The colour and the line below say which check the posture fails.</small>")
            lim = np.rad2deg(np.asarray([info["lower"], info["upper"]], float).T)
            home = np.zeros(len(lim)) if self.arm is None else np.rad2deg(np.clip(np.asarray(self.arm.meta.get("home", np.zeros(len(lim))), float), np.deg2rad(lim[:, 0]), np.deg2rad(lim[:, 1])))
            self.g_jog = [
                g.add_slider(f"{label} (deg)", min=float(lo), max=float(hi), step=0.5, initial_value=float(h))
                for label, (lo, hi), h in zip(joint_labels(info["joint_names"]), lim, home)
            ]
            self.g_jog_md = g.add_markdown("")
            for h in self.g_jog:
                h.on_update(lambda _e: None if self._jog_quiet else self._jog_by_hand())
            self.g_drag = None
            if self.arm is not None and self.arm.ik is not None:
                self._build_jog_ik(g)

        self._build_model_controls(g)

        if self.reach is not None:
            self._build_sampling(g)

    def _folder(self, label: str, expand_by_default: bool = True):
        h = self.server.gui.add_folder(label, expand_by_default=expand_by_default)
        self._gui_handles.append(h)
        return h

    def _header_md(self) -> str:
        info = self.result.arm_info
        lines = [f"**{info['name']}** · {len(info['joint_names'])} DOF · task: {info['task']}", f"<small>{info['description']}</small>"]
        if self.reach is not None:
            r = self.reach
            lv = r.levels()
            parts = [f"{LEVEL_NAMES[k]} {int((lv >= k).sum()):,}" for k in ((3, 4, 5, 6) if r.task != "position" else (3,))]
            lines.append(f"{r.n_positions:,} grid points × {r.n_orientations} orientations × up to {r.n_branches} IK solutions → "
                         f"{len(r.sol_index):,} working IK solutions in {_dur(r.seconds)}")
            lines.append("points: " + " · ".join(parts))
        else:
            lines.append("Workspace is a curve: shown as the FK cloud; IK grid skipped.")
        return "\n\n".join(lines)

    # ================================================================== 1. Points: what is asked (the ReachConfig)
    def _build_points_panel(self, g):
        """Step 1 of the pipeline (Zach, 2026-12-06: "panel order matches the pipeline"): the point-set generator, its
        voxel step per axis and the orientation set. The fields ARE the `ReachConfig`: Compute runs `analyze` with
        exactly them (the Python is shown); the named point sets of this result live here too."""
        can = self.arm is not None and self.arm.ik is not None
        oriented = self.reach.task != "position"
        self.g_points_folder = self._folder("Points")
        with self.g_points_folder:
            g.add_markdown("<small>Step 1: what is asked. A generator makes the grid points, each one is asked every "
                           "orientation below, and **Compute** runs `analyze` with exactly these fields"
                           + ("" if can else " (needs the live arm: this result was loaded without one)") + ".</small>")
            f = self._fields_from_result()
            self._fields_base = f
            self.g_gen = g.add_dropdown("Generator", GENERATORS if f.generator in GENERATORS else (*GENERATORS, f.generator),
                                        initial_value=f.generator, disabled=not can,
                                        hint="auto/box/sphere/cylinder/hull: the lattice kept inside that shape fitted to the FK cloud "
                                             "(auto = the one with the fewest points). your box: the lattice of the box below")
            self.g_step = g.add_vector3("Voxel step x, y, z (mm)", initial_value=tuple(f.step_mm), step=1.0, min=(0.5, 0.5, 0.5),
                                        disabled=not can, hint="Distance between neighbouring grid points along each axis")
            self.g_down = g.add_vector3("Down (approach) x, y, z", initial_value=tuple(f.down), step=0.1, disabled=not can,
                                        visible=oriented, hint="The direction that defines top-down and hemisphere; tilt is measured from it")
            self.g_tilt = g.add_number("Tilt step (°)", initial_value=f.tilt_step_deg, min=5.0, max=180.0, step=5.0, disabled=not can,
                                       visible=oriented, hint="Tilt rings: angle between approach directions")
            self.g_roll = g.add_number("Roll step (°)", initial_value=f.roll_step_deg, min=5.0, max=360.0, step=5.0, disabled=not can,
                                       visible=oriented, hint="Rolls about the tool axis at each direction")
            self.g_max = g.add_number("Angles up to (°)", initial_value=f.max_tilt_deg, min=0.0, max=180.0, step=5.0, disabled=not can,
                                      visible=oriented, hint="Tilt from the down direction: 0 = straight down only, 180 = every direction")
            self.g_pts_used = g.add_markdown(self._points_used_md())
            self.g_pts_code = g.add_markdown("")
            # WHY two buttons, not a group: viser button groups cannot be disabled, and Compute lights only once a field changed
            self.g_pts_compute = g.add_button("Compute", disabled=True, hint="analyze(arm, the ReachConfig above): FK cloud, grid, IK, joint maps")
            self.g_pts_reset = g.add_button("Reset", disabled=True, color="gray")
            self._build_box_controls(g, can)
            if self.result.points:
                self._build_set_controls(g)
        for h in (self.g_gen, self.g_step, self.g_down, self.g_tilt, self.g_roll, self.g_max):
            h.on_update(lambda _e: self._points_changed())
        self.g_pts_compute.on_click(lambda _e: self._compute_points())
        self.g_pts_reset.on_click(lambda _e: self._points_reset())
        self._fields_base = self._fields()  # the box as the gizmo starts (it matters only to the "your box" generator)
        self._points_code()

    def _fields_from_result(self) -> PointsFields:
        from .analyze import settings_of

        st = settings_of(self.result)
        cfg = self.result.reach_config or ReachConfig.from_legacy(self.result.config)
        f = PointsFields.from_config(cfg, step_m=st.get("step_xyz_m") or st.get("step_m"))
        if cfg.box is None:  # the "your box" fields start on the FK cloud's box, so picking it changes little
            box = self.result.config.get("box") or {}
            if box:
                f = PointsFields(**{**f.__dict__, "box_center": tuple(float(v) for v in box["center"]),
                                    "box_size": tuple(float(v) for v in box["size"])})
        return f

    def _fields(self) -> PointsFields:
        """The Points panel as a value (the box fields come from the box gizmo's fields)."""
        return PointsFields(generator=self.g_gen.value, step_mm=tuple(float(v) for v in self.g_step.value),
                            box_center=tuple(float(v) for v in self.g_box_center.value), box_size=tuple(float(v) for v in self.g_box_size.value),
                            down=tuple(float(v) for v in self.g_down.value), tilt_step_deg=float(self.g_tilt.value),
                            roll_step_deg=float(self.g_roll.value), max_tilt_deg=float(self.g_max.value))

    def _config(self) -> ReachConfig:
        return self._fields().to_config(self.result.reach_config)

    def _points_code(self):
        try:
            text = config_python(self._config())
        except ValueError as exc:
            text = f"# {exc}"
        self.g_pts_code.content = f"```python\n{text}\n```"

    def _points_used_md(self) -> str:
        from .analyze import settings_of

        st = settings_of(self.result)
        r = self.reach
        lattice = " × ".join(str(n) for n in st.get("lattice", []))
        shape = st.get("grid_shape_text", st.get("grid_shape", "box"))
        counts = st.get("grid_shape_points") or {}
        alt = (" (box would be " + f"{counts['box']:,}" + ")") if counts.get("box") and st.get("grid_shape") != "box" else ""
        orient = f" × {r.n_orientations} orientations" if r.task != "position" else ""
        return (f"<small>used: {r.n_positions:,} points ({lattice} lattice, inside the {shape}{alt}){orient} "
                f"= {r.n_positions * r.n_orientations:,} targets in {_dur(r.seconds)}"
                + (f"<br>{r.orientations.describe()}" if r.task != "position" else "") + "</small>")

    def _points_dirty(self) -> bool:
        a, b = self._fields(), self._fields_base
        if a.generator != b.generator:
            return True
        if a.generator == "your box" and (not np.allclose(a.box_center, b.box_center) or not np.allclose(a.box_size, b.box_size)):
            return True
        nums = ("step_mm", "down", "tilt_step_deg", "roll_step_deg", "max_tilt_deg")
        return any(not np.allclose(np.asarray(getattr(a, k), float), np.asarray(getattr(b, k), float), atol=1e-9) for k in nums)

    def _points_changed(self):
        if getattr(self, "_points_quiet", False):
            return
        dirty = self._points_dirty()
        self._settings_dirty = dirty
        self.g_pts_compute.disabled = not dirty
        self.g_pts_reset.disabled = not dirty
        self.g_pts_compute.color = "orange" if dirty else None
        self._points_code()
        if dirty:
            est = self._estimate_targets()
            self.g_pts_used.content = ("<small><b>Edited.</b> The old map is hidden until you Compute or Reset."
                                       + (f"<br>new: ≈ {est[0]:,} points × {est[1]} orientations ≈ {_dur(est[2])} for the reach map"
                                          if est else "") + "</small>")
        else:
            self.g_pts_used.content = self._points_used_md()
        self._redraw_workspace()

    def _estimate_targets(self):
        """(points, orientations, seconds) the edited panel would compute, from this map's own rate."""
        from .points import grid_for_cloud

        try:
            cfg = self._config()
            pts = self.result.cloud_p[np.all(np.isfinite(self.result.cloud_p), axis=1)]
            grid = grid_for_cloud(pts, step=cfg.step, grid_shape=cfg.grid_shape, box=None if cfg.box is None else Box(*cfg.box))
            O = 1 if self.reach.task == "position" else len(cfg.orientation.build())
        except Exception:
            return None
        rate = self.reach.seconds / max(1, self.reach.n_positions * self.reach.n_orientations)
        n = len(grid["positions"])
        return n, O, rate * n * O

    def _points_reset(self):
        self._points_quiet = True
        try:
            b = self._fields_base
            self.g_gen.value, self.g_step.value, self.g_down.value = b.generator, tuple(b.step_mm), tuple(b.down)
            self.g_tilt.value, self.g_roll.value, self.g_max.value = b.tilt_step_deg, b.roll_step_deg, b.max_tilt_deg
        finally:
            self._points_quiet = False
        self._points_changed()

    def _compute_points(self):
        """Run `analyze(arm, config)` with the panel's ReachConfig (and this result's named point sets), in memory; the
        saved result is unchanged. The new result replaces this arm's, and the viewer re-mounts it."""
        from .analyze import analyze

        if self.arm is None or self.arm.ik is None:
            return
        try:
            cfg = self._config()
        except ValueError as exc:
            self.g_pts_used.content = f"<small><b>{exc}</b></small>"
            return
        est = self._estimate_targets()
        if est and est[0] * est[1] > 4_000_000:
            self.g_pts_used.content = f"<small><b>{est[0] * est[1]:,} targets is too many</b> (limit 4,000,000): raise a step.</small>"
            return
        self.g_pts_compute.disabled = True
        self.g_pts_used.content = "<small>computing…</small>"
        t0 = time.perf_counter()
        sets = list(self.result.point_sets.values())
        with self.lock:
            new = analyze(self.arm, cfg, positions=sets or None)
        new.timings["viewer_compute"] = time.perf_counter() - t0
        self.results[self.name] = new
        self.mount(self.name)
        self.g_pts_used.content = self._points_used_md() + "<small> · computed here, not saved</small>"

    # ------------------------------------------------------------------ the box (gizmo): a generator and a point set
    def _build_box_controls(self, g, can: bool):
        """The box gizmo moves AND tilts in the 3-D view (viser's transform control; Zach's pick C2, 2026-11-23). It is
        the "your box" generator's box (level: its tilt is ignored there), a named point set (a posed lattice, added to
        the result with `with_points`), a single point at its centre, and Sampling's "only inside the box"."""
        s = self.server.scene
        size0 = max(self.step * 4, self.extent * 0.25)
        start = self.center + np.array([self.extent * 0.25, 0.0, 0.0])
        if self.planar:
            start[1] = 0.0
        f = self._fields_base
        center = f.box_center if f.generator == "your box" else tuple(round(float(v), 3) for v in start)
        size0 = round(size0, 2)
        size = f.box_size if f.generator == "your box" else ((float(size0),) * 3 if not self.planar else (float(size0), 0.0, float(size0)))
        g.add_markdown("**Box** <small>— drag the gizmo's arrows to move it, its rings to tilt it. The *your box* generator "
                       "uses it level; **Add box set** adds a denser named set; **Add point** asks one position (its centre).</small>")
        self.g_box_on = g.add_checkbox("Show box", initial_value=f.generator == "your box")
        self.g_box_center = g.add_vector3("Box centre (m)", initial_value=tuple(float(v) for v in center), step=0.01)
        self.g_box_rpy = g.add_vector3("Box roll / pitch / yaw (°)", initial_value=(0.0, 0.0, 0.0), step=1.0)
        self.g_box_size = g.add_vector3("Box size (m)", initial_value=tuple(float(v) for v in size), step=0.01)
        self.g_box_step = g.add_number("Box set step (mm)", initial_value=round(max(self.step / 2, 0.005) * 1000, 1), step=5.0, min=2.0)
        self.g_set_name = g.add_text("Set name", initial_value="box_1")
        btns = g.add_button_group("Add", ("Add box set", "Add point"))
        self.g_tool_md = g.add_markdown("")
        self.gizmo = s.add_transform_controls("/ask/gizmo", scale=self.extent * 0.25, position=tuple(center), visible=bool(self.g_box_on.value))
        self.box_handle = s.add_box("/ask/gizmo/box", color=(245, 159, 0), dimensions=tuple(max(1e-4, v) for v in size), wireframe=True,
                                    visible=bool(self.g_box_on.value))
        self.box_up = s.add_line_segments("/ask/gizmo/up", np.array([[[0, 0, 0], [0, 0, 1]]], np.float32) * float(size0) * 0.8,
                                          np.array((34, 139, 230), np.uint8), thickness=self.extent * 0.004, visible=bool(self.g_box_on.value))
        self._box_quiet = False
        self.gizmo.on_update(lambda _e: self._gizmo_moved())
        for h in (self.g_box_center, self.g_box_rpy):
            h.on_update(lambda _e: self._box_fields_changed())
        self.g_box_on.on_update(lambda _e: self._toggle_box())
        self.g_box_size.on_update(lambda _e: self._box_size_changed())
        btns.on_click(lambda e: self._add_set(e.target.value))

    def _box_size_changed(self):
        self.box_handle.dimensions = tuple(max(1e-4, v) for v in self.g_box_size.value)
        self._points_changed()

    def _gizmo_moved(self):
        """The gizmo was dragged: write its frame into the fields (without echoing back)."""
        if self._box_quiet:
            return
        self._box_quiet = True
        try:
            self.g_box_center.value = tuple(round(float(v), 4) for v in self.gizmo.position)
            self.g_box_rpy.value = tuple(round(float(v), 2) for v in matrix_rpy(wxyz_matrix(self.gizmo.wxyz)))
        finally:
            self._box_quiet = False
        self._points_changed()

    def _box_fields_changed(self):
        """A frame was typed: move the gizmo (and the box under it) there."""
        if self._box_quiet:
            return
        self._box_quiet = True
        try:
            self.gizmo.position = tuple(float(v) for v in self.g_box_center.value)
            self.gizmo.wxyz = tuple(float(v) for v in _wxyz(rpy_matrix(self.g_box_rpy.value)))
        finally:
            self._box_quiet = False
        self._points_changed()

    def _toggle_box(self):
        on = self.g_box_on.value
        self.gizmo.visible = on
        self.box_handle.visible = on
        self.box_up.visible = on

    def _box_pose(self) -> np.ndarray:
        return _gen_frames.pose(rpy_matrix(self.g_box_rpy.value), np.asarray(self.g_box_center.value, float))

    def _add_set(self, which: str):
        """Add the box (a posed lattice) or its centre (one point) as a named PositionSet: `result.with_points(...)`,
        asked with this result's orientation set and re-checks. It gets a checkbox below and is selected/drawn."""
        from . import points as _points

        if self.arm is None or self.arm.ik is None:
            return
        name = (self.g_set_name.value or "").strip() or "box_1"
        try:
            check_name(name)
        except ValueError as exc:
            self.g_tool_md.content = f"<small><b>{exc}</b></small>"
            return
        c = np.asarray(self.g_box_center.value, float)
        if which == "Add point":
            ps = _points.point(name, c)
            code = f"result.with_points(points.point({name!r}, ({', '.join(f'{v:.4g}' for v in c)})))"
        else:
            size = tuple(max(float(v), 0.0) for v in self.g_box_size.value)
            step = max(float(self.g_box_step.value), 0.5) / 1000.0
            ps = _points.lattice(name, Box((0.0, 0.0, 0.0), size), step, pose=self._box_pose())
            if len(ps) > 60_000:
                self.g_tool_md.content = f"<small><b>{len(ps):,} points is too many</b> — raise the step.</small>"
                return
            code = (f"result.with_points(points.lattice({name!r}, reach.Box((0, 0, 0), ({', '.join(f'{v:.4g}' for v in size)})), "
                    f"step={step:g}, pose=box_pose))")
        self.g_tool_md.content = f"<small>computing {len(ps):,} point{'s' if len(ps) != 1 else ''}…</small>"
        t0 = time.perf_counter()
        with self.lock:
            new = self.result.with_points(ps)
        self.results[self.name] = new
        self.result = new
        self._set_shown[name] = True
        self._sync_set_controls()
        self._redraw_sets()
        s = new.set_summary(name)
        share = s.get("share_at_least", {})
        pct = " · ".join(f"{k} {v if isinstance(v, str) else f'{100 * v:.0f}%'}" for k, v in share.items())
        self.g_tool_md.content = (f"<small><b>{name}</b>: {len(ps):,} point{'s' if len(ps) != 1 else ''} in "
                                  f"{_dur(time.perf_counter() - t0)} · {pct}</small>\n\n```python\n{code}\n```")
        if hasattr(self, "g_smp_set"):
            self.g_smp_set.options = tuple(self.result.points)
        if which == "Add point" or len(ps) == 1:
            self._select(0, layer=name)
        stem = name.rstrip("0123456789")
        n = int(name[len(stem):] or 1) if name[len(stem):].isdigit() else 1
        self.g_set_name.value = f"{stem}{n + 1}" if stem.endswith("_") else f"{name}_2"

    # ------------------------------------------------------------------ named point sets (in the Points panel)
    def _build_set_controls(self, g):
        """One checkbox per named point set: tick to show, untick to hide. "bubble" is the main map; every other set is
        drawn at its own voxel size, coloured like the main map, and its voxels are clickable too. WHY
        (docs/proposals/point-sets-2026-12-06.md): a dense belt and the coarse bubble disagree at the edge of reach."""
        self.g_sets_md = g.add_markdown("**Point sets** <small>— tick to show; each drawn at its own voxel size</small>")
        self.g_sets = {}
        for name in self.result.points:
            self._add_set_checkbox(g, name)

    def _add_set_checkbox(self, g, name: str):
        h = g.add_checkbox(self._set_label(name), initial_value=self._set_shown.get(name, True), hint=self._set_hint(name))
        h.on_update(lambda e, name=name: self._set_toggled(name, bool(e.target.value)))
        self.g_sets[name] = h  # removed with its folder on a re-mount

    def _sync_set_controls(self):
        g = self.server.gui
        if not hasattr(self, "g_sets"):
            with self.g_points_folder:
                self._build_set_controls(g)
            return
        for name in self.result.points:
            if name in self.g_sets:
                self.g_sets[name].label = self._set_label(name)
            else:
                with self.g_points_folder:
                    self._add_set_checkbox(g, name)

    def _set_label(self, name: str) -> str:
        """`belt · 189 pts @ 50 mm · top-down 100 %` / `pick/01 · pose ✓ 8 IK solutions` / `too_far · pose ✗ no IK solution`."""
        m = self.result.points[name]
        ps = self.result.point_set(name)
        if ps.kind == "pose":
            n = int(m.n_solutions.max())
            if n:
                return f"{name} · pose ✓ {n} IK solution{'s' if n > 1 else ''}"
            failed = [Code(int(c)) for c in m.code.reshape(-1) if c not in (Code.PAD, Code.OK)]
            worst = max(set(failed), key=failed.count) if failed else Code.NO_SOLUTION
            return f"{name} · pose ✗ {CODE_LABELS[worst]}"
        step = ps.step
        text = f"{name} · {m.n_positions:,} pt{'s' if m.n_positions != 1 else ''}" + (f" @ {step * 1000:.0f} mm" if step else "")
        if m.task != "position":
            text += " · top-down " + ("not tested" if 4 in m.untested_levels() else f"{100 * np.mean(m.levels() >= 4):.0f} %")
        return text

    def _set_hint(self, name: str) -> str:
        source = self.result.point_set(name).source
        generator = source.get("generator", "?")

        def short(v):
            if isinstance(v, float):
                return f"{v:.4g}"
            if isinstance(v, dict):
                return "{" + ", ".join(f"{k}: {short(x)}" for k, x in v.items()) + "}"
            if isinstance(v, (list, tuple)):
                return "(" + ", ".join(short(x) for x in v) + ")"
            return str(v)

        skip = ("generator", "grid_shape_json", "tool_pose", "pose", "grid_shape_points")
        return (f"{generator}: " + ", ".join(f"{k}={short(v)}" for k, v in source.items() if k not in skip))[:300]

    def _set_toggled(self, name: str, on: bool):
        self._set_shown[name] = on
        if name == "bubble":
            self._redraw_workspace()
        else:
            self._redraw_sets()

    def _redraw_sets(self):
        """Draw (or hide) every named set but the bubble, in the main map's colours, filters and hidden bins. Hidden in
        the failure view (it shows the bubble's failures only)."""
        if not self.result.set_maps or not hasattr(self, "g_color"):
            return
        failure_view = self._failure_mode()
        with self.lock:
            for i, name in enumerate(self.result.set_maps):
                shown = self._set_shown.get(name, True) and not failure_view
                root = f"/point_sets/s{i}"
                m = self._filtered(self.result.set_maps[name])
                if self.result.point_set(name).kind == "pose":
                    ok = bool(m.n_solutions.max())
                    T = m.target(0, 0)
                    self.server.scene.add_frame(f"{root}/frame", wxyz=tuple(float(v) for v in _wxyz(T[:3, :3])), position=tuple(float(v) for v in T[:3, 3]),
                                                axes_length=self.extent * 0.06, axes_radius=self.extent * 0.003, visible=shown)
                    self.server.scene.add_icosphere(f"{root}/dot", radius=self.step * 0.3, position=tuple(float(v) for v in T[:3, 3]),
                                                    color=TRAFFIC["good"] if ok else TRAFFIC["bad"], visible=shown)
                    continue
                color_by = self.g_color.value if not failure_view else "workspace"
                settings = dict(kind="all", color_by=color_by, voxel_scale=float(self.g_voxel.value), colormap=self.g_cmap.value,
                                reverse=bool(self.g_reverse.value), hidden=set() if failure_view else set(self._hidden))
                overlay = self.set_overlays.get(name)
                if overlay is None or overlay.reach is not m:
                    if overlay is not None:
                        overlay.remove()
                    step = self.result.point_set(name).step or self.step * 0.5
                    overlay = ReachOverlay(self.server, m, parent_frame=root, step=step,
                                           on_select=lambda p, name=name: self._select(p, layer=name), **settings)
                    self.set_overlays[name] = overlay
                    if not shown:
                        overlay.visible = False
                else:
                    overlay.update(visible=shown, **settings)
        self._sync_voxel_clicks()

    # ================================================================== 2. Workspace: how it is shown
    def _build_view_controls(self, g):
        oriented = self.reach.task != "position"
        colors = list(COLOR_BY) if oriented else ["workspace", "IK solutions", "consistency"]
        colors.append(FAILURE_MODE)
        self.g_color = g.add_dropdown("Colour by", tuple(colors), initial_value=colors[0], order=10,
                                      hint="workspace: the best level each point reaches · consistency: did FK of each IK answer land "
                                           "back on the target · failure reason: the points that do NOT work, coloured by why")
        self.g_cmap = g.add_dropdown("Colours", tuple(COLORMAPS), initial_value=DEFAULT_COLORMAP, order=11,
                                     hint="Perceptually uniform maps (matplotlib's); consistency is always a traffic light")
        self.g_reverse = g.add_checkbox("Reverse (high = dark)", initial_value=False, order=12)
        # the failure view's own options (shown only in that mode)
        self.g_fail_points = g.add_dropdown("Failing points", FAILING, initial_value=FAILING[0], order=13, visible=False,
                                            hint="unreachable: no orientation works there · any failing orientation: also reachable "
                                                 "points that lose some orientations (judged on those)")
        self.g_fail_rule = g.add_dropdown("Reason shown", RULES, initial_value=RULES[0], order=14, visible=False,
                                          hint="closest: the reason nearest to working found at the point (fix it and the point comes "
                                               "back) · most common: the reason most IK answers there ended on")
        self.g_holes = g.add_checkbox("Holes only", initial_value=False, order=15, visible=False,
                                      hint="Only the failing points the workspace encloses: no path to outside the grid")
        self.g_hole_kind = g.add_dropdown("Hole kind", HOLE_KINDS, initial_value=HOLE_KINDS[0], order=16, visible=False,
                                          hint="per layer: enclosed within its own horizontal layer (a belt, a table) · 3-D voids: "
                                               "enclosed in every direction")
        levels = tuple(HOLE_LEVELS) if oriented else ("reachable",)
        self.g_hole_level = g.add_dropdown("Holes in", levels, initial_value=levels[0], order=17, visible=False,
                                           hint="the workspace whose enclosed gaps you want")
        self._hidden = {"0"}  # the empty bin starts hidden: the map shows where something works
        self._legend_rows: list[tuple[str, object]] = []
        self._legend_mode = None
        self.g_legend_note = g.add_markdown("", order=50)
        # WHY "Cube size": "Voxel step" names the grid step in the Points panel
        self.g_voxel = g.add_slider("Cube size (drawn)", min=0.1, max=1.0, step=0.05, initial_value=0.9 if self.planar else 0.55, order=61)
        self.g_cut = g.add_dropdown("Cut", ("none", "x", "y", "z"), initial_value="none", order=62)
        self.g_cut_at = g.add_slider("Cut at (m)", min=-1.0, max=1.0, step=0.005, initial_value=0.0, disabled=True, order=63)
        self.g_blob = g.add_checkbox("Blob (surface)", initial_value=False, order=64)
        for h in (self.g_voxel, self.g_blob, self.g_cut_at, self.g_reverse, self.g_fail_rule, self.g_hole_kind, self.g_hole_level):
            h.on_update(lambda _e: self._redraw_workspace())
        for h in (self.g_fail_points, self.g_holes):  # a new set of failing points: every reason shows again
            h.on_update(lambda _e: (self._hidden.clear(), self._redraw_workspace()))
        self.g_cmap.on_update(lambda _e: self._redraw_workspace())
        self.g_color.on_update(lambda _e: self._color_changed())
        self.g_cut.on_update(lambda _e: self._cut_changed())

    def _failure_mode(self) -> bool:
        return getattr(self, "g_color", None) is not None and self.g_color.value == FAILURE_MODE

    def _color_changed(self):
        """The legend list follows what is coloured (Zach, 2026-11-23); the failure view starts with every reason on,
        the others with their empty bin hidden."""
        fail = self._failure_mode()
        self._hidden = set() if fail else {"0"}
        heat = not fail and color_mode(self.reach, self.g_color.value) != "consistency"
        self.g_cmap.disabled = not heat
        self.g_reverse.disabled = not heat
        for h in (self.g_fail_points, self.g_fail_rule, self.g_holes, self.g_hole_kind, self.g_hole_level):
            h.visible = fail
        self.g_blob.visible = not fail
        self._redraw_workspace()
        self._redraw_sets()

    def _sync_legend(self, rows: list[dict], mode: str, total: int):
        """One checkbox per legend bin: label + count, swatch and count bar drawn by DECORATE_JS."""
        labels = [f"{r['label']} · {r['count']:,}" for r in rows]
        keys = [r["key"] for r in rows]
        if self._legend_mode != mode or [k for k, _ in self._legend_rows] != keys:
            for _k, h in self._legend_rows:
                h.remove()
            self._legend_rows = []
            with self.g_ws_folder:
                for i, (row, label) in enumerate(zip(rows, labels)):
                    h = self.server.gui.add_checkbox(label, initial_value=row["key"] not in self._hidden, order=20 + i * 0.01,
                                                     hint=row["meaning"])
                    h.on_update(lambda e, key=row["key"]: self._legend_toggled(key, e.target.value))
                    self._legend_rows.append((row["key"], h))
            self._legend_mode = mode
        else:
            self._legend_quiet = True  # WHY: keep the ticks true to `_hidden` without re-entering the toggle
            try:
                for (key, h), label in zip(self._legend_rows, labels):
                    if h.label != label:
                        h.label = label
                    if bool(h.value) != (key not in self._hidden):
                        h.value = key not in self._hidden
            finally:
                self._legend_quiet = False
        top = max([r["count"] for r in rows] + [1])
        legend = {label: {"rgb": [int(c) for c in r["rgb"]], "frac": r["count"] / top} for label, r in zip(labels, rows)}
        try:
            from viser_3d_viewer.shim import send_replaceable_javascript

            send_replaceable_javascript(self.server, f"window.__rrLegend = {json.dumps(legend)}; window.__rrApply && window.__rrApply();",
                                        key="robot-reach-legend")
        except Exception:  # plain viser: the counts in the labels still say it
            pass

    def _legend_toggled(self, key: str, on: bool):
        if getattr(self, "_legend_quiet", False):
            return
        (self._hidden.discard if on else self._hidden.add)(key)
        self._redraw_workspace()

    def _current_layer(self):
        """The bubble's map on screen, filtered to the allowed IK configurations."""
        return self._filtered(self.reach)

    def _sel_reach(self):
        """The map the selection is in: the bubble, or a named set whose voxel was clicked."""
        m = self.result.points.get(self.sel_layer, self.reach) if self.sel_layer != "bubble" else self.reach
        return self._filtered(m)

    def _redraw_workspace(self):
        reach = self._current_layer()
        if reach is None:
            self.g_legend.content = self._code_legend(np.unique(self.result.cloud_code))
            return
        cut = None
        if self.g_cut.value != "none":
            axis = "xyz".index(self.g_cut.value)
            # WHY keep the far half: the cut face then faces the camera, so you look INTO the map
            cut = (axis, float(self.g_cut_at.value), bool(self.home_direction[axis] >= 0))
        # WHY hidden while edited: an edited Points panel no longer describes the map on screen
        stale = self._settings_dirty
        fail = self._failure_mode()
        dim = self.sel_point is not None or self.arm_q is not None
        settings = dict(visible=not stale and not fail and self._set_shown.get("bubble", True), kind="all",
                        color_by="workspace" if fail else self.g_color.value, voxel_scale=float(self.g_voxel.value),
                        blob=self.g_blob.value and not fail, cut=cut, dim=dim, colormap=self.g_cmap.value,
                        reverse=bool(self.g_reverse.value), hidden=set() if fail else set(self._hidden))
        with self.lock:
            # the overlay is the same seam a host scene uses (overlay.add_reach_map); one per layer
            if self.overlay is None or self.overlay.reach is not reach:
                if self.overlay is not None:
                    self.overlay.remove()
                self.overlay = ReachOverlay(self.server, reach, parent_frame="/workspace", step=self.step,
                                            on_select=self._select, **{k: v for k, v in settings.items() if k != "visible"})
                if not settings["visible"]:
                    self.overlay.visible = False
            else:
                self.overlay.update(**settings)
        if fail:
            self._redraw_failures(reach, cut, dim, stale)
            self._sync_voxel_clicks()
            return
        self._remove("/failures")
        self.visible_index = self.overlay.shown_index if not stale else np.zeros(0, int)
        self._redraw_sets()
        mode = color_mode(reach, self.g_color.value)
        rows = [r for r in self.overlay.bins if r["count"] > 0 or r["key"] == "0"]
        self._sync_legend(rows, mode, reach.n_positions)
        note = ""
        if mode == "workspace" and reach.task != "position":
            note = "<br>" + "<br>".join(f"<b>{LEVEL_NAMES[k]}</b>: {LEVEL_MEANINGS[k]}" for k in (3, 4, 5, 6)) + \
                   "<br>Nested: each includes the next; a point is counted at the highest it reaches."
        elif mode == "fraction of orientations":
            note = f"<br>Colour = the share of the {reach.n_orientations} orientations reachable there."
        self.g_legend_note.content = f"<small>{note[4:]}</small>" if note else ""
        filt = "" if self._allowed() is None else " · IK configurations filtered"
        shown = "map hidden: Points edited" if stale else f"{len(self.visible_index):,} of {reach.n_positions:,} grid points shown"
        blob = self.overlay.legend.split("<br>", 1)[1] if "<br>blob" in self.overlay.legend else ""
        self.g_legend.content = f"<small>{shown}{filt}" + (f" · {blob}" if blob else "") + "</small>"

    # ------------------------------------------------------------------ the failure view (proposals 1 + 2, accepted)
    def failure_rows(self, reach=None) -> tuple[np.ndarray, np.ndarray, list[dict], object]:
        """(idx, reason, legend rows, holes or None) of the failure view as its controls stand: which points fail, the
        reason each is coloured by, one row per reason present (key = the code's name), and the holes when "Holes only"
        is on (only enclosed points are kept then)."""
        reach = self._current_layer() if reach is None else reach
        holes = None
        if self.g_holes.value:
            level = HOLE_LEVELS.get(self.g_hole_level.value, "reachable")
            holes = find_holes(reach.positions, self.step_xyz, reach.workspace(level))
            mask = holes.slice_hole if self.g_hole_kind.value == HOLE_KINDS[0] else holes.void
            idx = np.nonzero(mask)[0]
            code = reach.code[idx].copy()
            code[reach.valid_mask[idx]] = Code.PAD  # judge only what fails there
            reason = dominant_failure(code, self.g_fail_rule.value)
        else:
            idx, reason = failing_points(reach, self.g_fail_points.value, self.g_fail_rule.value)
        counts = {int(c): int(n) for c, n in zip(*np.unique(reason, return_counts=True))}
        rows = []
        for c in CLOSEST_FIRST:
            if counts.get(int(c)) and holes is not None and c == Code.NO_SOLUTION:
                rows.append({"key": c.name, "label": f"{CODE_LABELS[c]} (enclosed)", "rgb": HOLE_RGB, "count": counts[int(c)],
                             "meaning": reason_text(c) + ", enclosed by the workspace"})
            elif counts.get(int(c)):
                # WHY plain words in the label and the robot_msgs name in the hint: "environment collision (SCENE_COLLISION)"
                # wrapped onto four lines in the panel's label column
                rows.append({"key": c.name, "label": CODE_LABELS[c], "rgb": FAILURE_COLORS[c],
                             "count": counts[int(c)], "meaning": reason_text(c)})
        return idx, reason, rows, holes

    def _redraw_failures(self, reach, cut, dim: bool, stale: bool):
        """Colour by failure reason: every failing point a voxel in the failure palette, one legend row per reason (click
        to hide), the reach map itself hidden so the two are never confused. "Holes only" keeps the enclosed ones."""
        idx, reason, rows, holes = self.failure_rows(reach)
        keep = ~np.isin(reason, [int(Code[k]) for k in self._hidden if k in Code.__members__])
        if cut is not None:
            axis, value, keep_below = cut
            coord = reach.positions[idx, axis]
            keep &= (coord <= value + 1e-9) if keep_below else (coord >= value - 1e-9)
        if stale:
            keep[:] = False
        shown, why = idx[keep], reason[keep]
        # WHY "no IK solution" small and faint: it is the arm's outside (nothing to fix); the other reasons are what you
        # came for. In the holes view every enclosed point is full size: each one is a gap worth seeing.
        empty = (why == Code.NO_SOLUTION) & (holes is None)
        self._fail_full, self._fail_empty = shown[~empty], shown[empty]
        size = self.step * float(self.g_voxel.value)
        rgb = failure_rgb(why)
        if holes is not None:
            rgb[why == Code.NO_SOLUTION] = HOLE_RGB
        with self.lock:
            for name, sub, scale, opacity, index in (("voxels", ~empty, 1.0, 0.5 if dim else None, self._fail_full),
                                                     ("empty", empty, 0.35, 0.1 if dim else 0.5, self._fail_empty)):
                path = f"/failures/{name}"
                if not sub.any():
                    self._remove(path)
                    continue
                h = self.server.scene.add_batched_meshes_simple(
                    path, CUBE_V * size * scale, CUBE_F, batched_wxyzs=np.tile([1.0, 0.0, 0.0, 0.0], (int(sub.sum()), 1)),
                    batched_positions=reach.positions[shown[sub]].astype(np.float32), batched_colors=rgb[sub], lod="off", opacity=opacity)
                h.on_click(lambda e, index=index: self._select(int(index[e.instance_index])) if e.instance_index is not None
                           and e.instance_index < len(index) else None)
            if holes is not None:
                inside = reach.workspace(HOLE_LEVELS.get(self.g_hole_level.value, "reachable"))
                v, f = voxel_surface(reach.positions[inside], self.step)
                if len(f):
                    self.server.scene.add_mesh_simple("/failures/shell", v.astype(np.float32), f, color=(46, 160, 67), opacity=0.1,
                                                      side="double", flat_shading=True)
            else:
                self._remove("/failures/shell")
        self.visible_index = shown
        self._fail_shown = shown
        self._sync_legend(rows, "failures", reach.n_positions)
        what = "with no working orientation" if self.g_fail_points.value == FAILING[0] else "with at least one failing orientation"
        if holes is not None:
            kind = self.g_hole_kind.value
            n = holes.n_slice_holes if kind == HOLE_KINDS[0] else holes.n_voids
            what = (f"enclosed by the {self.g_hole_level.value} workspace: {n} {'hole' if n == 1 else 'holes'} ({kind})"
                    + self._holes_table(reach, holes))
            self.g_legend_note.content = ("<small>A hole: failing grid points with no path to outside the grid through other "
                                          "failing points (per layer: within its own z layer). Faint green: the workspace surface."
                                          "</small>")
        else:
            self.g_legend_note.content = ("<small>The reach map is hidden in this view: every voxel is a point that fails, "
                                          "coloured by why. Untick a reason to hide it; click a voxel to step through its "
                                          "IK answers.</small>")
        self.g_legend.content = (f"<small><b>{len(idx):,}</b> of {reach.n_positions:,} grid points {what} · "
                                 f"{len(shown):,} shown · reason = {self.g_fail_rule.value}</small>")

    def _holes_table(self, reach, holes) -> str:
        lab = holes.slice_label if self.g_hole_kind.value == HOLE_KINDS[0] else holes.void_label
        rows = []
        for k in np.unique(lab[lab > 0]):
            pts = np.nonzero(lab == k)[0]
            c = reach.positions[pts].mean(0)
            why = dominant_failure(np.where(reach.code[pts] == Code.OK, Code.PAD, reach.code[pts]))
            vals, counts = np.unique(why, return_counts=True)
            rows.append((len(pts), c, Code(int(vals[np.argmax(counts)]))))
        rows.sort(key=lambda r: -r[0])
        lines = [f"#{i + 1} · {n} pt{'s' if n > 1 else ''} at ({c[0]:+.2f}, {c[1]:+.2f}, {c[2]:+.2f}) m · "
                 f"{swatch_html(FAILURE_COLORS.get(top, (200, 200, 200)))} {CODE_LABELS[top]}" for i, (n, c, top) in enumerate(rows[:6])]
        more = [f"… {len(rows) - 6} more"] if len(rows) > 6 else []
        return ("<br>" + "<br>".join(lines + more)) if lines else ""

    # ------------------------------------------------------------------ IK configurations (A1)
    def _build_config_controls(self, g):
        """One row per question, toggles (Zach's pick A1, 2026-11-23); filters the steppers, the map and the joint-range
        histograms. Tags come from each solution's posture (`configurations`)."""
        self._filter_cache = {}
        r = self.reach
        cfgs = r.configurations
        self._cfg_sel = None
        if cfgs is None or r.sol_config is None or not cfgs.questions:
            return
        self._cfg_sel = [set(range(len(q.options))) for q in cfgs.questions]
        with self._folder("IK configurations"):
            g.add_markdown("<small>Which IK solutions count. Each question keeps at least one answer; "
                           "a solution is tagged from its own posture, never from the solver's slot.</small>")
            self.g_cfg_rows = []
            for i, question in enumerate(cfgs.questions):
                h = g.add_button_group(cfgs.label(question), chip_labels(question.options, self._cfg_sel[i]), hint=question.rule)
                h.on_click(lambda e, i=i: self._cfg_clicked(i, e.target.value))
                self.g_cfg_rows.append(h)
            self.g_cfg_md = g.add_markdown(self._cfg_summary())

    def _cfg_clicked(self, i: int, label: str):
        question = self.reach.configurations.questions[i]
        option = question.options.index(label[len(CHIP_ON):] if label.startswith((CHIP_ON, CHIP_OFF)) else label)
        self._cfg_sel[i] = toggle_choice(self._cfg_sel[i], option, len(question.options))
        self.g_cfg_rows[i].options = chip_labels(question.options, self._cfg_sel[i])
        self.g_cfg_md.content = self._cfg_summary()
        self._refresh_ranges_figure()
        self._redraw_workspace()
        if self.sel_point is not None:
            self._select(self.sel_point, layer=self.sel_layer)

    def _allowed(self):
        cfgs = self.reach.configurations if self.reach is not None else None
        if not getattr(self, "_cfg_sel", None) or cfgs is None:
            return None
        allowed = cfgs.allowed_from(self._cfg_sel)
        return None if allowed.all() else allowed

    def _filtered(self, reach):
        """`reach` with only the allowed IK configurations (cached per map and choice)."""
        allowed = self._allowed()
        if reach is None or allowed is None or reach.sol_config is None:
            return reach
        key = (id(reach), tuple(bool(v) for v in allowed))
        if key not in self._filter_cache:
            self._filter_cache = {k: v for k, v in self._filter_cache.items() if k[1] == key[1]}
            self._filter_cache[key] = reach.filtered(allowed)
        return self._filter_cache[key]

    def _cfg_summary(self) -> str:
        cfgs = self.reach.configurations
        allowed = cfgs.allowed_from(self._cfg_sel)
        r = self._filtered(self.reach)
        lv = r.levels()
        kinds = (3, 4, 5, 6) if r.task != "position" else (3,)
        counts = " · ".join(f"{LEVEL_NAMES[k]} {int((lv >= k).sum()):,}" for k in kinds)
        return (f"<small><b>{int(allowed.sum())} of {cfgs.n_configurations} IK configurations allowed</b> → {counts} points; "
                f"{len(r.sol_index):,} working IK solutions</small>")

    def _refresh_ranges_figure(self):
        """Joint-range histograms of the working solutions the current filter allows."""
        if "joint ranges" not in getattr(self, "_figures", {}) or self.reach is None:
            return
        try:
            from .plots import figure_rgb, ranges_figure
        except ImportError:
            return
        r = self._filtered(self.reach)
        info = self.result.arm_info
        limits = np.stack([info["lower"], info["upper"]], axis=1).astype(float)
        ranges = ranges_of(info["joint_names"], limits, r.sol_q.astype(float))
        note = "" if r is self.reach else f"filtered: {self._cfg_summary_plain()}"
        self._figures["joint ranges"] = figure_rgb(ranges_figure(ranges, info["name"], note=note))
        if self.g_fig.value == "joint ranges":
            self._picture_changed()

    def _cfg_summary_plain(self) -> str:
        cfgs = self.reach.configurations
        return " · ".join(f"{q.name} {'/'.join(q.options[i] for i in sorted(sel))}" for q, sel in zip(cfgs.questions, self._cfg_sel))

    # ================================================================== 3. Selected point: two steppers
    def _build_selection_controls(self, g):
        with self._folder("Selected point"):
            g.add_markdown("<small>Click a voxel. **Step orientation** keeps the IK configuration and walks the orientations it "
                           "works at; **Step IK solution** keeps the orientation and walks every IK solution there, the "
                           "rejected ones too (red ghost), each with the reason the analysis stored.</small>")
            self.g_sel_md = g.add_markdown("_Click a voxel to put the arm there._")
            self.g_ori = g.add_slider("Orientation", min=1, max=2, step=1, initial_value=1, disabled=True)
            self.g_ori_btns = g.add_button_group("Step orientation", ORI_BUTTONS)
            self.g_ik = g.add_slider("IK solution", min=1, max=2, step=1, initial_value=1, disabled=True)
            self.g_ik_btns = g.add_button_group("Step IK solution", IK_BUTTONS)
            self.g_sol_md = g.add_markdown("")
            self.g_res_md = g.add_markdown("")
            g.add_markdown("<small>Esc, a click on empty space or **Clear** deselects.</small>")
            self.g_arm_idle = g.add_checkbox("Arm when nothing is selected", initial_value=False,
                                             hint="Off: the arm hides when nothing is selected. On: it stays at the Jog pose.")
        self._step_quiet = False
        self.g_ori.on_update(lambda _e: None if self._step_quiet else self._goto_orientation(int(self.g_ori.value) - 1))
        self.g_ik.on_update(lambda _e: None if self._step_quiet else self._goto_answer(int(self.g_ik.value) - 1))
        self.g_ori_btns.on_click(lambda e: self.step_orientation(-1 if e.target.value.startswith("◀") else +1))
        self.g_ik_btns.on_click(lambda e: self._clear_selection() if e.target.value == CLEAR_LABEL
                                else self.step_ik_solution(-1 if e.target.value.startswith("◀") else +1))
        self.g_arm_idle.on_update(lambda _e: self._idle_arm())

    def _select(self, p: int, layer: str = "bubble"):
        """Select grid point p of a map (the bubble, or a named set): show its straightest-down working answer."""
        was_selected = self.sel_point is not None
        self.sel_point = int(p)
        self.sel_layer = layer if layer in self.result.points else "bubble"
        reach = self._sel_reach()
        if not was_selected:
            self._redraw_workspace()
        self.answers = PointAnswers(reach, self.sel_point)
        self._rejected = {}
        o, i = self.answers.first()
        self.sel_o = o
        self.sel_at = self.answers.answers_at(o)
        self.sel_i = i
        a = self.sel_at[i] if self.sel_at else None
        self.sel_key = self.answers.key_of(a) if a is not None and a.ok else None
        self.sel_walk = self.answers.orientation_walk(self.sel_key)
        lv = int(reach.levels()[self.sel_point])
        x, y, z = reach.positions[self.sel_point]
        where = "" if self.sel_layer == "bubble" else f" · set **{self.sel_layer}**"
        self.g_sel_md.content = (
            f"**({x:+.3f}, {y:+.3f}, {z:+.3f}) m** · {LEVEL_NAMES.get(lv, lv)}{where}\n\n"
            f"{len(reach.solutions(self.sel_point))} working IK solutions over every orientation · "
            f"{self.answers.n_working_orientations}/{reach.n_orientations} orientations work"
            + ("" if self._allowed() is None else " · IK configurations filtered")
        )
        self.g_res_md.content = self._resolution_md(reach)
        self._show_answer()

    # the steppers' state -> sliders, labels, the arm
    @property
    def sel_answer(self):
        return self.sel_at[self.sel_i] if self.sel_at and 0 <= self.sel_i < len(self.sel_at) else None

    def step_orientation(self, d: int):
        """Next / previous orientation where the current IK configuration works (wraps)."""
        if self.answers is None or not self.sel_walk:
            return
        i = self.sel_walk.index(self.sel_o) if self.sel_o in self.sel_walk else (-1 if d > 0 else 0)
        self._goto_orientation(step_index(i, len(self.sel_walk), d))

    def _goto_orientation(self, i: int):
        if self.answers is None or not self.sel_walk:
            return
        o = self.sel_walk[int(np.clip(i, 0, len(self.sel_walk) - 1))]
        self.sel_o = o
        self.sel_at = self.answers.answers_at(o)
        same = self.answers.works(self.sel_key, o) if self.sel_key is not None else None
        self.sel_i = next((k for k, a in enumerate(self.sel_at) if same is not None and a.slot == same.slot), 0)
        self._show_answer()

    def step_ik_solution(self, d: int):
        """Next / previous IK answer at the current orientation, rejected ones included (wraps)."""
        if self.answers is None or not self.sel_at:
            return
        self._goto_answer(step_index(self.sel_i, len(self.sel_at), d))

    def _goto_answer(self, i: int):
        if self.answers is None or not self.sel_at:
            return
        self.sel_i = int(np.clip(i, 0, len(self.sel_at) - 1))
        a = self.sel_answer
        self.sel_key = self.answers.key_of(a)
        self.sel_walk = self.answers.orientation_walk(self.sel_key)
        self._show_answer()

    def _sync_steppers(self):
        n_o, n_ik = len(self.sel_walk), len(self.sel_at)
        i_o = self.sel_walk.index(self.sel_o) if self.sel_o in self.sel_walk else None
        self._step_quiet = True
        try:
            self.g_ori.max = max(2, n_o)
            self.g_ori.value = 1 if i_o is None else i_o + 1
            self.g_ori.disabled = n_o < 2
            self.g_ik.max = max(2, n_ik)
            self.g_ik.value = self.sel_i + 1 if n_ik else 1
            self.g_ik.disabled = n_ik < 2
        finally:
            self._step_quiet = False
        return i_o, n_o, n_ik

    def stepper_labels(self) -> tuple[str, str]:
        """("orientation 3/16", "IK solution 2/8"): what the two steppers say now."""
        i_o = self.sel_walk.index(self.sel_o) if self.sel_o in self.sel_walk else None
        ori = f"orientation {'–' if i_o is None else i_o + 1}/{len(self.sel_walk)}"
        return ori, f"IK solution {step_label(self.sel_i, len(self.sel_at))}"

    def _rejected_joints(self, o: int, slot: int):
        """Joints of a REJECTED answer, only to draw it: a reach map stores no joints for those, so the solver is asked
        for this one target (no checks re-run; the reason shown is the stored one). None when it returns none."""
        key = (self.sel_layer, self.sel_point, o)
        if key not in self._rejected:
            q = None
            try:
                with self.lock:
                    qq, _code = self.arm.inverse(self._sel_reach().target(self.sel_point, o)[None])
                q = np.asarray(qq, float)[0]
            except Exception:
                q = None
            self._rejected[key] = q
        q = self._rejected[key]
        if q is None or slot >= len(q) or not np.all(np.isfinite(q[slot])):
            return None
        return q[slot]

    def _show_answer(self):
        reach = self._sel_reach()
        if self.sel_point is None or reach is None:
            return
        p, o = self.sel_point, self.sel_o
        pos = reach.positions[p]
        i_o, n_o, n_ik = self._sync_steppers()
        self.target_dot.position = tuple(float(v) for v in pos)
        self.target_dot.visible = True
        if reach.task != "position":
            self.target.position = tuple(float(v) for v in pos)
            self.target.wxyz = tuple(float(v) for v in _wxyz(reach.orientations.R[o]))
            self.target.visible = True
        else:
            self.target.visible = False
        ori_label, ik_label = self.stepper_labels()
        self.g_ori.label = f"Orientation ({n_o})"
        self.g_ik.label = f"IK solution ({n_ik})"
        tilt, roll = np.rad2deg(reach.orientations.tilt[o]), np.rad2deg(reach.orientations.roll[o])
        orient = "" if reach.task == "position" else f" · tilt {tilt:.0f}° from down, roll {roll:.0f}° (#{o + 1} of {reach.n_orientations})"
        a = self.sel_answer
        cfgs = reach.configurations
        works_for = ""
        if self.sel_key is not None and self.sel_key[0] == "config" and cfgs is not None:
            works_for = f" where **{cfgs.name(self.sel_key[1])}** works"
        elif self.sel_key is not None:
            works_for = f" where IK slot {self.sel_key[1] + 1} works"
        if i_o is None and n_o:
            works_for += " — it fails at this one"
        head = (f"**{ori_label}**{works_for}{orient}\n\n" if reach.task != "position"
                else "<small>Position-only arm: one target per point, so only the IK solutions step.</small>\n\n")
        if a is None:
            self._draw_arm(None)
            self.g_sol_md.content = head + "_No IK answer here at all (every solver slot empty)._"
            return
        if a.ok:
            name = f"IK configuration: {cfgs.name(a.config)}" if a.config is not None and cfgs is not None else f"IK slot {a.slot + 1}"
            self.g_sol_md.content = (f"{head}**{ik_label}** · {swatch_html(CODE_COLORS[Code.OK])} OK · {name}\n\n"
                                     f"{_deg_labelled(a.q)}")
            self._jog_set(a.q)
            return
        q = self._rejected_joints(o, a.slot)
        drawn = ("drawn as a red ghost (joints asked from the solver for this one target, only to draw it)" if q is not None
                 else "**no joints returned** for it")
        self.g_sol_md.content = (f"{head}**{ik_label}** · {swatch_html(FAILURE_COLORS.get(Code(a.code), (200, 200, 200)))} "
                                 f"✗ **{reason_text(a.code)}** (IK slot {a.slot + 1}; stored by the analysis) · {drawn}"
                                 + (f"\n\n{_deg_labelled(q)}" if q is not None else ""))
        self._draw_arm(q, ghost=True)

    def select_nearest(self, xyz, solution: int = 1):
        """Select the shown voxel nearest to xyz (the scripted twin of a click); `solution` = the IK-solution stepper's
        1-based position at the first orientation."""
        if len(self.visible_index) == 0:
            return None
        reach = self._current_layer()
        d = np.linalg.norm(reach.positions[self.visible_index] - np.asarray(xyz, float), axis=1)
        p = int(self.visible_index[int(np.argmin(d))])
        self._select(p)
        if solution != 1 and self.sel_at:
            self._goto_answer(int(np.clip(solution, 1, len(self.sel_at))) - 1)
        return p

    def _select_pose(self, p: int, o: int, q, layer: str = "bubble"):
        """Select grid point p at orientation o with the working answer whose joints are q (a sampled pose)."""
        self._select(p, layer=layer)
        self.sel_o = o
        self.sel_at = self.answers.answers_at(o)
        self.sel_i = next((k for k, a in enumerate(self.sel_at) if a.ok and np.allclose(a.q, q, atol=1e-6)), 0)
        a = self.sel_answer
        self.sel_key = self.answers.key_of(a) if a is not None else None
        self.sel_walk = self.answers.orientation_walk(self.sel_key)
        self._show_answer()

    def _cloud_help(self, plain: bool = False) -> str:
        """What the FK cloud is and what its colours say, from what the code did (`fk_cloud`, `analyze`)."""
        res = self.result
        n, dof = len(res.cloud_q), len(res.arm_info["joint_names"])
        how = (f"a {round(n ** (1 / dof))}-per-joint grid" if dof <= 2 else f"{n:,} uniform random samples") + " of the joint limits"
        grid = ""
        if self.reach is not None:
            from .analyze import settings_of

            shape = settings_of(self.result).get("grid_shape_text", "box")
            grid = (f" The voxel grid is fitted around it ({shape}, one voxel of padding): {self.reach.n_positions:,} points, "
                    f"step {self.step * 1000:.0f} mm. The voxels themselves come from IK at each grid point, not from these dots.")
        text = (f"FK cloud: {how}, each pushed through FK; a dot is where the tool lands.{grid} "
                f"Dot colour = that joint posture's own check (limits, what the FK reports, torque, singular):")
        if plain:
            return text.rstrip(":") + "."
        return f"<small>{text} " + self._code_legend(np.unique(res.cloud_code))[len("<small>"):]

    def _resolution_md(self, reach) -> str:
        """The angular resolution behind "N / M orientations" (Zach, 2026-11-23)."""
        if reach.task == "position":
            return "<small>Position-only arm: one target per point, no orientations.</small>"
        return f"<small>Orientations tried here: {reach.orientations.describe()}.</small>"

    def _code_legend(self, codes) -> str:
        return "<small>" + " ".join(
            f"{swatch_html(CODE_COLORS[Code(int(c))])} {CODE_LABELS[Code(int(c))]}" for c in codes if c != Code.PAD
        ) + "</small>"

    # ------------------------------------------------------------------ deselect
    def _on_voxel_click(self, event):
        """What a voxel click does (the overlay calls `_select` with the point index)."""
        if self._failure_mode():
            index = self._fail_full
            if event.instance_index is not None and event.instance_index < len(index):
                self._select(int(index[event.instance_index]))
            return
        if self.overlay is not None:
            self.overlay._clicked(event)

    def _cut_changed(self):
        reach = self._current_layer()
        if self.g_cut.value == "none" or reach is None:
            self.g_cut_at.disabled = True
        else:
            axis = "xyz".index(self.g_cut.value)
            lo, hi = float(reach.positions[:, axis].min()), float(reach.positions[:, axis].max())
            self.g_cut_at.min, self.g_cut_at.max = round(lo, 3), round(hi, 3)
            self.g_cut_at.value = round((lo + hi) / 2, 3)
            self.g_cut_at.disabled = False
        self._redraw_workspace()

    def _clear_selection(self, keep_arm: bool = False):
        """The deselected state: no point, voxels undimmed, the arm hidden (or at the Jog pose when "Arm when nothing is
        selected" is on). `keep_arm`: the caller poses the arm itself next (a joint-map pick, a sample)."""
        self.sel_point = None
        self.answers = None
        self.sel_at, self.sel_walk = [], []
        self.target.visible = False
        self.target_dot.visible = False
        if hasattr(self, "g_sel_md"):
            self.g_sel_md.content = "_Click a voxel to put the arm there._"
            self.g_sol_md.content = ""
            self.g_res_md.content = ""
            self.g_ori.disabled = True
            self.g_ik.disabled = True
            self.g_ori.label, self.g_ik.label = "Orientation", "IK solution"
        if not keep_arm:
            self._idle_arm()
        self._redraw_workspace()

    def _idle_arm(self):
        if self.sel_point is not None:
            return
        if getattr(self, "g_arm_idle", None) is not None and self.g_arm_idle.value:
            self._jog_changed()
        else:
            self._draw_arm(None)

    def _install_deselect(self):
        """Esc (a key listener in the page) and a click on empty space both clear the selection; the joint-map picture
        takes clicks (MAP_CLICK_JS)."""
        try:
            from viser_3d_viewer.shim import send_javascript

            send_javascript(self.server, ESCAPE_JS)
            send_javascript(self.server, DECORATE_JS)
            send_javascript(self.server, MAP_CLICK_JS)
        except Exception:  # plain viser: the Clear button, empty clicks and typed angles still work
            pass
        try:
            self.server.scene.on_click()(self._scene_clicked)
        except Exception:  # a viser without scene clicks
            pass

    def _scene_clicked(self, event):
        """A click anywhere in the 3-D view (viser calls it after a voxel's own click). Deselect only
        when the ray misses every voxel, the arm, the target and the box."""
        if self.sel_point is None:
            return
        o, d = np.asarray(event.ray_origin, float), np.asarray(event.ray_direction, float)
        if not self._ray_hits_something(o, d):
            self._clear_selection()

    def _ray_hits_something(self, o, d) -> bool:
        reach = self._current_layer()
        if reach is not None and len(self.visible_index):
            half = 0.5 * self.step * max(float(self.g_voxel.value), 0.6)
            if ray_hits_boxes(o, d, reach.positions[self.visible_index], half).any():
                return True
        for ov in self.set_overlays.values():
            if len(ov.shown_index) and ray_hits_boxes(o, d, ov.reach.positions[ov.shown_index], 0.5 * ov.step).any():
                return True
        if self.arm_q is not None:
            with self.lock:
                chain = self.arm.chain(self.arm_q[None])[0]
            t = np.linspace(0, 1, 12)[:, None, None]
            dense = (chain[:-1][None] * (1 - t) + chain[1:][None] * t).reshape(-1, 3)
            if ray_near_points(o, d, dense, max(0.03, self.extent * 0.06)):
                return True
        if self.target_dot.visible and ray_near_points(o, d, np.asarray(self.target_dot.position)[None], self.step):
            return True
        box_on = getattr(self, "g_box_on", None) is not None and self.g_box_on.value
        if box_on:
            c = np.asarray(self.gizmo.position, float)
            if ray_hits_boxes(o, d, c[None], np.asarray(self.g_box_size.value, float) / 2 + 1e-3).any() or ray_near_points(o, d, c[None], self.extent * 0.3):
                return True
        return False

    # ================================================================== 4. Joint space, linked to the 3-D view
    def _build_joint_space(self, g, res):
        """The 2R pictures, kept prominent (open by default, right under the selection). WHY linked (Zach, 2026-12-06):
        a selected Cartesian solution is marked at its (q_i, q_j) on the picture, and a click on the picture poses the
        arm there and marks its tool point in 3-D."""
        with self._folder("Joint space", expand_by_default=True):
            g.add_markdown("<small>Joint space: each cell one posture of the two joints on the axes, coloured by its check. "
                           "The ring is the arm's posture now; click the picture (or type two angles) to pose the arm there "
                           "and mark its tool point in 3-D.</small>")
            self._figures, self._frames, self._maps_by_name = {}, {}, {}
            try:
                self._make_figures(res)
            except ImportError:
                pass
            if self._figures:
                names = tuple(self._figures)
                first = next((n for n in names if n in self._frames), names[0])
                self.g_fig = g.add_dropdown("Picture", names, initial_value=first)
                self.g_img = g.add_image(self._figures[first], format="png")
                self._img_shown = self._figures[first]
                self.g_pick = g.add_text(PICK_LABEL, initial_value="", hint="Two angles in degrees, the picture's x then y joint")
                self.g_pick_md = g.add_markdown("")
                self.g_fig_md = g.add_markdown("")
                self.g_fig.on_update(lambda _e: self._picture_changed())
                self.g_pick.on_update(lambda _e: None if getattr(self, "_pick_quiet", False) else self._joint_pick(self.g_pick.value))
                self._build_sweep_controls(g)
                self._picture_changed()
            else:
                self.g_fig = None
                g.add_markdown("_Install the `plot` extra for the joint-space pictures._")

    def _make_figures(self, res):
        """Every 2-D figure (as `plots.figures`), keeping where each joint map's axes sit in its picture (`MapFrame`)."""
        from .plots import figure_name, figure_rgb, joint_line_figure, joint_map_figure, plane_figure, ranges_figure

        tl = res.arm_info.get("torque_limits")
        names = res.arm_info["joint_names"]
        limits = np.stack([res.arm_info["lower"], res.arm_info["upper"]], axis=1).astype(float)
        for jm in res.joint_maps:
            name = figure_name(jm)
            self._maps_by_name[name] = jm
            if len(jm.axes) == 1:
                self._figures[name] = figure_rgb(joint_line_figure(jm, torque_limits=tl))
                continue
            fig = joint_map_figure(jm, joint_names=names, limits=limits)
            self._frames[name] = MapFrame.of(fig, fig.axes[0])
            self._figures[name] = figure_rgb(fig)
        self._figures["joint ranges"] = figure_rgb(ranges_figure(res.ranges, res.arm_info["name"]))
        if res.reach is not None and res.reach.task == "position" and np.ptp(res.reach.positions[:, 1]) == 0:
            self._figures["Cartesian plane: IK solutions"] = figure_rgb(plane_figure(res))

    def _picture_changed(self):
        name = self.g_fig.value
        self._marked = None
        self._mark_joint_map(force=True)
        jm = self._maps_by_name.get(name)
        info = self.result.arm_info
        limits = np.stack([info["lower"], info["upper"]], axis=1).astype(float)
        frame = self._frames.get(name)
        self.g_pick.visible = frame is not None
        if frame is not None:
            self.g_pick.label = f"{PICK_LABEL[:-6]} ({' , '.join(f'J{a + 1}' for a in jm.axes)} °)".replace(" , ", ", ")
            try:
                from viser_3d_viewer.shim import send_replaceable_javascript

                send_replaceable_javascript(self.server, f"window.__rrMapFrame = {json.dumps(frame.__dict__)};", key="robot-reach-map-frame")
            except Exception:
                pass
        if jm is None:
            text = ("One histogram per joint: bar height = the share of the working IK solutions at that angle (10° bins); "
                    "the grey band is the joint's limits. Follows the IK configurations filter.") if name == "joint ranges" else ""
        elif jm.mode == "sweep":
            from .plots import SWEEP_PRECEDENCE

            text = (f"**How this is made:** {jm.sweep_text(info['joint_names'], limits)}.<br>{SWEEP_PRECEDENCE}"
                    "<br>A click keeps the arm's other joints where they are.")
        elif len(jm.axes) == 1:
            text = "The joint alone, every other joint held; the line is its static gravity torque."
        else:
            others = [j for j in range(len(jm.q0)) if j not in jm.axes]
            held = ", ".join(f"{joint_label(info['joint_names'], j)} {np.rad2deg(jm.q0[j]):.0f}°" for j in others)
            text = (f"**How this is made:** one posture per cell; the other joints held at {held} (a click poses them there too)."
                    if others else "The whole joint space of this arm.")
        self.g_fig_md.content = f"<small>{text}</small>" if text else ""
        if getattr(self, "g_sweep_folder", None) is not None:
            self.g_sweep_folder.visible = jm is not None and jm.mode == "sweep"

    def _mark_joint_map(self, force: bool = False):
        """Ring the arm's current (q_i, q_j) on the shown joint map (re-sent only when the ring moves)."""
        if getattr(self, "g_fig", None) is None:
            return
        name = self.g_fig.value
        jm, frame = self._maps_by_name.get(name), self._frames.get(name)
        px = None
        if jm is not None and frame is not None and self.arm_q is not None:
            px = frame.to_pixel(*np.rad2deg(self.arm_q[list(jm.axes)]))
        key = (name, None if px is None else (round(px[0]), round(px[1])), self.arm_ghost)
        if key == self._marked and not force:
            return
        self._marked = key
        img = self._figures[name] if px is None else mark(self._figures[name], px, color=GHOST_RGB if self.arm_ghost else (255, 196, 0), frame=frame)
        # WHY compare before sending: re-sending the same image revokes its blob mid-load
        if getattr(self, "_img_shown", None) is not img:
            self.g_img.image = img
            self._img_shown = img
        if jm is not None and frame is not None and self.arm_q is not None:
            a, b = np.rad2deg(self.arm_q[list(jm.axes)])
            where = "on the picture" if px is not None else "off the picture"
            self.g_pick_md.content = f"<small>arm now: J{jm.axes[0] + 1} {a:+.1f}°, J{jm.axes[1] + 1} {b:+.1f}° ({where})</small>"
        elif hasattr(self, "g_pick_md"):
            self.g_pick_md.content = ""

    def joint_pick(self, a_deg: float, b_deg: float):
        """Pose the arm at the shown joint map's (a, b) (deg): a slice keeps its other joints at the picture's own, a
        sweep at the arm's current ones. Marks the tool point in 3-D; returns the posture (rad)."""
        jm = self._maps_by_name.get(self.g_fig.value) if getattr(self, "g_fig", None) is not None else None
        if jm is None or len(jm.axes) != 2 or self.arm is None:
            return None
        base = np.asarray(jm.q0, float).copy() if jm.mode == "slice" else (
            self.arm_q.copy() if self.arm_q is not None else np.deg2rad([h.value for h in self.g_jog]))
        q = base.copy()
        q[list(jm.axes)] = np.deg2rad([a_deg, b_deg])
        q = np.clip(q, self.arm.limits[:, 0], self.arm.limits[:, 1])
        if self.sel_point is not None:
            self._clear_selection(keep_arm=True)
        self._jog_set(q)
        with self.lock:
            T, ok = self.arm.forward(q[None])
        if ok[0]:
            self.pick_dot.position = tuple(float(v) for v in T[0, :3, 3])
            self.pick_dot.visible = True
        else:
            self.pick_dot.visible = False
        return q

    def _joint_pick(self, text: str):
        pair = parse_pair(text)
        if pair is None:
            if text.strip():
                self.g_pick_md.content = "<small>type two angles in degrees, e.g. <code>-45, 90</code></small>"
            return
        self.joint_pick(*pair)

    def _build_sweep_controls(self, g):
        """Narrow the range each other joint is sampled over, then recompute the sweep (needs the arm)."""
        self.g_sweep_folder = None
        sweeps = [jm for jm in self._maps_by_name.values() if jm.mode == "sweep"]
        if self.arm is None or not sweeps:
            return
        jm = sweeps[0]
        info = self.result.arm_info
        self.g_sweep_folder = g.add_folder("Sweep: other joints' ranges", expand_by_default=False)
        with self.g_sweep_folder:
            self.g_sweep_ranges = {}
            for j in range(self.arm.dof):
                if j in jm.axes:
                    continue
                lo, hi = np.rad2deg(self.arm.limits[j])
                rng = np.rad2deg(jm.other_ranges[j]) if jm.other_ranges is not None else (lo, hi)
                self.g_sweep_ranges[j] = g.add_multi_slider(f"{joint_label(info['joint_names'], j)} (deg)", min=float(lo), max=float(hi),
                                                            step=1.0, initial_value=(float(rng[0]), float(rng[1])))
            self.g_sweep_n = g.add_number("Postures per cell", initial_value=int(jm.n_sweep or 48), min=4, max=400, step=4)
            btn = g.add_button("Recompute sweep")
            self.g_sweep_md = g.add_markdown("")
        btn.on_click(lambda _e: self._recompute_sweep())

    def _recompute_sweep(self):
        from .plots import figure_name, figure_rgb, joint_map_figure

        name = next((n for n, jm in self._maps_by_name.items() if jm.mode == "sweep"), None)
        if name is None:
            return
        old = self._maps_by_name[name]
        cfg = self.result.config
        ranges = {j: np.deg2rad(h.value) for j, h in self.g_sweep_ranges.items()}
        self.g_sweep_md.content = "computing…"
        t0 = time.perf_counter()
        with self.lock:
            jm = joint_map(self.arm, old.axes, mode="sweep", n=len(old.grids[0]), n_sweep=int(self.g_sweep_n.value),
                           floor_z=cfg.get("floor_z"), singular_tol=max(cfg.get("singular_tol", 0.0), 0.02), w_ref=cfg.get("w_ref"),
                           other_ranges=ranges)
        info = self.result.arm_info
        limits = np.stack([info["lower"], info["upper"]], axis=1).astype(float)
        fig = joint_map_figure(jm, joint_names=info["joint_names"], limits=limits)
        self._frames[name] = MapFrame.of(fig, fig.axes[0])
        self._figures[name] = figure_rgb(fig)
        assert figure_name(jm) == name
        self._maps_by_name[name] = jm
        self.g_sweep_md.content = f"<small>recomputed in {_dur(time.perf_counter() - t0)}</small>"
        if self.g_fig.value == name:
            self._picture_changed()
        else:
            self.g_fig.value = name

    # ================================================================== 5. Jog: sliders, tool dragger, IK solutions here
    def _build_jog_ik(self, g):
        """The tool dragger (a MoveIt-style interactive marker: viser's transform control on the tool; dragging solves IK
        and keeps the working solution nearest to the current joints) and a stepper over every IK solution at the tool
        pose, rejected ones included with their reason."""
        self.g_drag = g.add_checkbox("Tool dragger", initial_value=False,
                                     hint="Show a gizmo on the tool: drag it and IK moves the arm (the solution nearest to where it is)")
        self.g_jog_ik = g.add_slider("IK solutions at the tool", min=1, max=2, step=1, initial_value=1, disabled=True)
        self.g_jog_btns = g.add_button_group("Step IK solution here", JOG_IK_BUTTONS)
        self.g_jog_ik_md = g.add_markdown("<small>▶ lists every IK solution at the tool's pose now.</small>")
        planar = self.planar
        self.tool_gizmo = self.server.scene.add_transform_controls(
            "/jog/tool", scale=max(0.08, self.extent * 0.18), visible=False,
            active_axes=(True, not planar, True), disable_rotations=self.arm.task == "position" or planar,
            disable_sliders=planar,
            # WHY no depth test: the tool sits inside the (see-through) voxels, which hid the gizmo's arrows
            depth_test=False)
        self._tool_quiet = False
        self.g_drag.on_update(lambda _e: self._drag_toggled())
        self.tool_gizmo.on_update(lambda _e: None if self._tool_quiet else self._tool_dragged())
        self.g_jog_ik.on_update(lambda _e: None if self._jog_ik_quiet else self._jog_show(int(self.g_jog_ik.value) - 1))
        self.g_jog_btns.on_click(lambda e: self.step_jog_solution(-1 if e.target.value.startswith("◀") else +1))
        self._jog_ik_quiet = False

    def _jog_q(self) -> np.ndarray:
        return np.deg2rad([h.value for h in self.g_jog])

    def _jog_set(self, q):
        """Draw the arm at q (OK colouring by its check) with the Jog sliders following silently.

        WHY quiet, then one draw at q (2026-12-06, Zach: Next ▶ took ~5 s on bam_fb_v2): each slider assignment fired a
        redraw, so one step posed the arm dof+1 times; now the sliders follow silently and the arm is drawn once."""
        q = np.asarray(q, float)
        self._jog_quiet = True
        try:
            for h, v in zip(self.g_jog, np.rad2deg(q)):
                h.value = float(np.clip(v, h.min, h.max))
        finally:
            self._jog_quiet = False
        self._jog_changed(q)

    def _jog_by_hand(self):
        """A Jog slider moved by hand: the tool pose changed, so the listed IK solutions are stale."""
        self._jog_list = None
        self._jog_changed()

    def _tool_pose(self, q) -> np.ndarray | None:
        with self.lock:
            T, ok = self.arm.forward(np.asarray(q, float)[None])
        return T[0] if ok[0] else None

    def _place_tool_gizmo(self, q):
        if self.g_drag is None or not self.g_drag.value:
            return
        T = self._tool_pose(q)
        if T is None:
            return
        self._tool_quiet = True
        try:
            self.tool_gizmo.position = tuple(float(v) for v in T[:3, 3])
            self.tool_gizmo.wxyz = tuple(float(v) for v in _wxyz(T[:3, :3]))
        finally:
            self._tool_quiet = False

    def _dragging(self) -> bool:
        return getattr(self, "g_drag", None) is not None and bool(self.g_drag.value)

    def _sync_voxel_clicks(self):
        """While the tool dragger is on, the voxels take no clicks. WHY (measured 2026-12-06 in headless Chrome): the tool
        sits inside the map, so a press on the gizmo's arrow hit a clickable voxel in front of it first and the drag never
        reached the gizmo; with the voxels unbound the same press drags the tool. Off again, every redraw re-binds them."""
        if not self._dragging():
            return
        handles = getattr(self.server.scene, "_handle_from_node_name", {})
        for name, h in list(handles.items()):
            if name.startswith(("/workspace/", "/point_sets/", "/failures/")) and hasattr(h, "remove_click_callback"):
                try:
                    h.remove_click_callback("all")
                except Exception:  # removed meanwhile
                    pass

    def _drag_toggled(self):
        on = bool(self.g_drag.value)
        self.tool_gizmo.visible = on
        self._redraw_workspace()  # unbinds (on) or re-binds (off) the voxel clicks
        if on:
            q = self.arm_q if self.arm_q is not None else self._jog_q()
            if self.arm_q is None:
                self._jog_changed(q)
            self._place_tool_gizmo(q)

    def _solve_here(self, T) -> list[tuple[int, int, np.ndarray | None]]:
        """Every IK answer at T: [(slot, code, q or None)], working first then closest-to-working, PAD dropped. One
        `checked_inverse` call (every re-check the analysis runs)."""
        cfg = self.result.config
        with self.lock:
            q, code = checked_inverse(self.arm, np.asarray(T, float)[None], floor_z=cfg.get("floor_z"),
                                      singular_tol=cfg.get("singular_tol", 0.0) or 0.0, w_ref=cfg.get("w_ref"))
        rank = {int(c): i for i, c in enumerate(CLOSEST_FIRST)}
        out = []
        for b, c in enumerate(code[0]):
            if c == Code.PAD:
                continue
            qb = q[0, b]
            out.append((b, int(c), qb if np.all(np.isfinite(qb)) else None))
        return sorted(out, key=lambda r: (r[1] != Code.OK, rank.get(r[1], 99), r[0]))

    def tool_drag_to(self, T):
        """What a drag of the tool gizmo does: IK at T, the working solution nearest the current joints; else the arm
        stays and the panel says why (the closest-to-working reason). Returns the chosen joints or None."""
        T = np.asarray(T, float)
        now = self.arm_q if self.arm_q is not None else self._jog_q()
        answers = self._solve_here(T)
        self._jog_list, self._jog_T = answers, T
        ok = [r for r in answers if r[1] == Code.OK]
        if not ok:
            why = answers[0][1] if answers else int(Code.NO_SOLUTION)
            self.g_jog_ik_md.content = (f"<small>{swatch_html(FAILURE_COLORS.get(Code(why), (200, 200, 200)))} ✗ no working IK solution "
                                        f"at the dragged pose: <b>{reason_text(why)}</b> ({len(answers)} answers; step them with ▶). "
                                        "The arm stays where it was.</small>")
            self._sync_jog_stepper(None)
            return None
        k = closest_working(np.array([r[2] for r in ok]), np.zeros(len(ok), np.int8), now)
        self._jog_i = answers.index(ok[k])
        self._sync_jog_stepper(self._jog_i)
        self._jog_set(ok[k][2])
        n_ok = len(ok)
        self.g_jog_ik_md.content = (f"<small>✓ IK solution {self._jog_i + 1}/{len(answers)} (the working one nearest to where the arm "
                                    f"was; {n_ok} work here)</small>")
        return ok[k][2]

    def _tool_dragged(self):
        T = np.eye(4)
        T[:3, :3] = wxyz_matrix(self.tool_gizmo.wxyz)
        T[:3, 3] = np.asarray(self.tool_gizmo.position, float)
        if self.arm.task == "position" or self.planar:  # orientation is not asked: keep the arm's own
            now = self._tool_pose(self.arm_q if self.arm_q is not None else self._jog_q())
            if now is not None:
                T[:3, :3] = now[:3, :3]
            if self.planar:
                T[1, 3] = now[1, 3] if now is not None else 0.0
        self.tool_drag_to(T)

    def _sync_jog_stepper(self, i):
        n = len(self._jog_list or [])
        self._jog_ik_quiet = True
        try:
            self.g_jog_ik.max = max(2, n)
            self.g_jog_ik.value = 1 if i is None else i + 1
            self.g_jog_ik.disabled = n < 2
            self.g_jog_ik.label = f"IK solutions at the tool ({n})"
        finally:
            self._jog_ik_quiet = False

    def step_jog_solution(self, d: int):
        """Next / previous IK solution at the tool's pose now (listed on the first press, rejected ones included)."""
        if self._jog_list is None:
            q = self.arm_q if self.arm_q is not None and not self.arm_ghost else self._jog_q()
            T = self._tool_pose(q)
            if T is None:
                self.g_jog_ik_md.content = "<small>FK has no tool pose for this posture: nothing to solve.</small>"
                return
            self._jog_list, self._jog_T = self._solve_here(T), T
            same = [i for i, r in enumerate(self._jog_list) if r[2] is not None and np.allclose(r[2], q, atol=1e-6)]
            self._jog_i = same[0] if same else 0
            self._jog_show(self._jog_i)
            return
        self._jog_show(step_index(self._jog_i, len(self._jog_list), d))

    def _jog_show(self, i: int):
        if not self._jog_list:
            self.g_jog_ik_md.content = "<small>No IK answer at this pose.</small>"
            return
        self._jog_i = int(np.clip(i, 0, len(self._jog_list) - 1))
        slot, code, q = self._jog_list[self._jog_i]
        self._sync_jog_stepper(self._jog_i)
        label = step_label(self._jog_i, len(self._jog_list))
        cfgs = getattr(self.arm, "configurations", None)  # the live arm's: it can tag a posture (a loaded map's may not)
        if code == Code.OK:
            name = ""
            if cfgs is not None and cfgs.tag is not None:
                name = f" · {cfgs.name(int(cfgs.configuration(np.asarray(q, float)[None])[0]))}"
            self.g_jog_ik_md.content = f"<small><b>IK solution {label}</b> · ✓ OK (slot {slot + 1}){name}</small>"
            self._jog_set(q)
        else:
            drawn = "red ghost" if q is not None else "<b>no joints returned</b>"
            self.g_jog_ik_md.content = (f"<small><b>IK solution {label}</b> · {swatch_html(FAILURE_COLORS.get(Code(code), (200, 200, 200)))} "
                                        f"✗ <b>{reason_text(code)}</b> (slot {slot + 1}) · {drawn}</small>")
            self._draw_arm(q, ghost=True)

    def _jog_changed(self, q=None):
        """Pose the arm at q (default: the Jog sliders), coloured by its code, and say what it is."""
        if self.arm is None:
            return
        q = self._jog_q() if q is None else np.asarray(q, float)
        cfg = self.result.config
        with self.lock:
            code = int(self.arm.check(q[None], floor_z=cfg.get("floor_z"), singular_tol=max(cfg.get("singular_tol", 0.0), 0.02), w_ref=cfg.get("w_ref"))[0])
            T, ok = self.arm.forward(q[None])
            tau = self.arm.gravity_torque(q[None])
        self._draw_arm(q, color=(40, 44, 52) if code == Code.OK else CODE_COLORS[Code(code)], code=code)
        tip = T[0, :3, 3]
        tau_txt = "" if tau is None else f"\n\ngravity torque [{', '.join(f'{t:+.2f}' for t in tau[0])}] N·m"
        touching = ""
        if is_collision(code):
            parts = sorted(self.contact)
            touching = "\n\n<small>in contact (red): " + (", ".join(parts) if parts else "the red skeleton points") + "</small>"
        self.g_jog_md.content = (
            f"{swatch_html(CODE_COLORS[Code(code)])} **{CODE_LABELS[Code(code)]}**"
            + (f" · tool ({tip[0]:+.3f}, {tip[1]:+.3f}, {tip[2]:+.3f}) m" if ok[0] else "")
            + tau_txt + touching
        )
        self._place_tool_gizmo(q)

    # ================================================================== Robot model
    def _build_model_controls(self, g):
        """Robot model: which meshes to draw (visual / collision / both / none), opacity, and what the
        collision check really uses."""
        if self.arm is None:
            return
        with self._folder("Robot model", expand_by_default=bool(self.mesh_handles)):
            g.add_markdown("<small>How the arm is drawn, and where its collision answers come from.</small>")
            shows = model_shows([self.arm.meshes[i] for i, _ in self.mesh_handles])
            self.g_skeleton = None
            if self.mesh_handles:
                self.g_model = g.add_dropdown("Show mesh", shows, initial_value=shows[0])
                self.g_opacity = g.add_slider("Opacity", min=0.1, max=1.0, step=0.05, initial_value=1.0)
                self.g_skeleton = g.add_checkbox("Show skeleton", initial_value=True,
                                                 hint="The chain of joint points drawn over the meshes")
                self.g_model.on_update(lambda _e: self._model_changed())
                self.g_opacity.on_update(lambda _e: self._pose_meshes())
                self.g_skeleton.on_update(lambda _e: self._model_changed())
            else:
                self.g_model = None
                self.g_opacity = None
                g.add_markdown("<small>Skeleton only: this arm has no meshes.</small>")
            note = collision_note(self.arm, self.result.config.get("floor_z"))
            mesh_note = self.arm.meta.get("mesh_note")
            if mesh_note:
                note += f"<br>Meshes: {mesh_note}"
            g.add_markdown(f"<small>{note} A colliding pose shows its contact points and parts red.</small>")

    def _model_changed(self):
        if self.arm_q is not None:
            self._draw_arm(self.arm_q, code=Code.ENVIRONMENT_COLLISION if self.contact else None, ghost=self.arm_ghost)

    # ================================================================== 6. Sampling: send the arm to checked poses
    def _build_sampling(self, g):
        """Sampling (Zach, 2026-12-06): send the arm anywhere in the computed workspace, through the downstream API
        (`result.workspace(set)` -> a region -> `.inside(box)` -> `.sample` / `.nearest_ok_pose`), so what the panel does
        is exactly what a script would. A box set can be sampled directly: pick it as the source."""
        oriented = self.reach.task != "position"
        with self._folder("Sampling", expand_by_default=False):
            g.add_markdown("<small>Send the arm to checked poses of the computed workspace: sample a region (optionally "
                           "only inside the Points box), or go to the checked pose nearest a point. Every pose is a grid "
                           "point × an orientation IK solved, with that solution's joints; nothing is re-solved.</small>")
            self.g_smp_set = g.add_dropdown("Sample from", tuple(self.result.points), initial_value="bubble",
                                            hint="The point set whose checked poses are drawn (a box set: sample it directly)")
            regions = REGIONS if oriented else ("reachable",)
            self.g_smp_region = g.add_dropdown("Region", regions, initial_value=regions[0],
                                               hint="reachable: any orientation works there · top_down / hemisphere / dexterous: "
                                                    "the poses of that level")
            self.g_smp_box = g.add_checkbox("Only inside the box", initial_value=False, hint="The Points panel's box (its tilt too)")
            self.g_smp_xyz = g.add_vector3("Go to (m)", initial_value=tuple(round(float(v), 3) for v in self.center), step=0.01)
            btns = g.add_button_group("Send the arm", ("Sample a pose", "Go to nearest"))
            self.g_smp_md = g.add_markdown("")
            self.g_smp_code = g.add_markdown("")
        self._rng = np.random.default_rng(0)
        btns.on_click(lambda e: self.sample_pose() if e.target.value == "Sample a pose" else self.go_nearest())

    def _region(self):
        """The Sampling panel's region and the Python that builds it."""
        name = self.g_smp_set.value
        ws = self.result.workspace(name)
        region = ws.regions[self.g_smp_region.value]
        code = f"result.workspace({name!r}).{self.g_smp_region.value}"
        if self.g_smp_box.value:
            zone = box_zone(self.g_box_center.value, self.g_box_size.value, self.g_box_rpy.value)
            region = region.inside(zone)
            code += f".inside({zone!r})"
        allowed = self._allowed()
        if allowed is not None and ws.configurations.n_configurations == len(allowed):
            region = region.only(allowed)
            code += ".only(allowed)"
        return region, code

    def _go(self, T, q, configuration: str, text: str):
        """Put the arm at a sampled pose: select it (bubble: the steppers then walk from there) and say what it is."""
        name = self.g_smp_set.value
        m = self.result.points[name]
        p = int(np.argmin(np.linalg.norm(m.positions - T[:3, 3], axis=1)))
        o = 0 if m.task == "position" else int(np.argmin(np.linalg.norm((m.orientations.R - T[:3, :3]).reshape(len(m.orientations), -1), axis=1)))
        self._select_pose(p, o, q, layer=name)
        self.g_smp_md.content = (f"<small>{text} · ({T[0, 3]:+.3f}, {T[1, 3]:+.3f}, {T[2, 3]:+.3f}) m · {configuration}<br>"
                                 f"{_deg_labelled(q)}</small>")

    def sample_pose(self):
        """One random checked pose of the region (`region.sample(1, rng)`)."""
        try:
            region, code = self._region()
            if not region.n_solutions:
                self.g_smp_md.content = "<small><b>This region is empty</b> (nothing checked works there).</small>"
                return None
            s = region.sample(1, self._rng)
        except ValueError as exc:
            self.g_smp_md.content = f"<small><b>{exc}</b></small>"
            return None
        self._go(s.pose[0], s.q[0], s.configuration_name(0), f"sampled 1 of {region.n_solutions:,} checked poses")
        self.g_smp_code.content = f"```python\nregion = {code}\nregion.sample(1, rng)\n```"
        return s

    def go_nearest(self):
        """The checked pose of the region nearest to the typed point (`region.nearest_ok_pose(xyz)`)."""
        xyz = np.asarray(self.g_smp_xyz.value, float)
        try:
            region, code = self._region()
            near = region.nearest_ok_pose(xyz)
        except ValueError as exc:
            self.g_smp_md.content = f"<small><b>{exc}</b></small>"
            return None
        self._go(near.pose, near.q, near.configuration, f"nearest checked pose, {near.distance_m * 1000:.0f} mm away")
        self.g_smp_code.content = (f"```python\nregion = {code}\nregion.nearest_ok_pose(({', '.join(f'{v:.3g}' for v in xyz)}))\n```")
        return near

    # ================================================================== lifecycle
    def run(self, block: bool = True):
        if self.viewer is not None:
            self.viewer.print_ready()
        else:
            print(f"READY {self.url}", flush=True)
        if not block:
            return self
        if self.viewer is not None:
            self.viewer.serve_forever()
        else:
            try:
                while True:
                    time.sleep(1.0)
            except KeyboardInterrupt:
                self.server.stop()
        return self

    def stop(self):
        if self.viewer is not None:
            self.viewer.stop()
        else:
            self.server.stop()
