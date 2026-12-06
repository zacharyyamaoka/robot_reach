"""What every viewer prototype shares: the REAL `ReachViewer` (robot_reach.viewer), subclassed, plus one extra folder.

    class FailureViewer(ProtoViewer):
        FOLDER = "Failures"
        def build_extra(self, g): ...          # inside the folder, after the stock panel
        def on_point(self, p): ...             # after the stock selection ran

WHY subclass the real viewer, not a fresh viser page: the question is how each proposal fits the existing viewer
(its settings card, legend, IK-configuration filter, selection stepper, Jog). A subclass changes nothing in src/
(another lane edits viewer.py) and every screenshot shows the stock panel beside the proposal.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import robot_reach as rr
from robot_reach.codes import CODE_LABELS, Code
from robot_reach.overlay import CUBE_F, CUBE_V
from robot_reach.viewer import ReachViewer

from arms import OUT

# WHY a failure palette (finding, 2026-12-06): codes.CODE_COLORS paints JOINT_LIMIT (230,230,230), FK_FAIL (205) and
# NO_SOLUTION (242) near-white on purpose ("white means empty"). On a layer whose whole point is the failures, three of
# the reasons are then indistinguishable from empty. This layer keeps NO_SOLUTION light grey (the arm cannot get
# there: genuinely empty) and gives every POLICY reason a saturated colour (Okabe-Ito where it can).
FAILURE_COLORS: dict[Code, tuple[int, int, int]] = {
    Code.NO_SOLUTION: (215, 215, 215),
    Code.JOINT_LIMIT: (0, 114, 178),
    Code.SINGULAR: (124, 77, 255),
    Code.TORQUE_LIMIT: (230, 159, 0),
    Code.SELF_COLLISION: (176, 30, 45),
    Code.ENVIRONMENT_COLLISION: (240, 110, 90),
    Code.COLLISION: (220, 53, 69),
    Code.FK_MISMATCH: (214, 51, 132),
    Code.FK_FAIL: (120, 94, 60),
    Code.EXCLUDED: (150, 150, 150),
}
# "closest to working" first: the reason you would fix to get the point back (plots._dominant_failure's order)
CLOSEST_FIRST = (Code.SINGULAR, Code.TORQUE_LIMIT, Code.SELF_COLLISION, Code.ENVIRONMENT_COLLISION, Code.COLLISION,
                 Code.JOINT_LIMIT, Code.FK_MISMATCH, Code.FK_FAIL, Code.NO_SOLUTION)


def dominant_failure(code: np.ndarray, rule: str = "closest") -> np.ndarray:
    """(P, O, S) codes -> (P,) one failure per point. "closest": the reason nearest to working present anywhere at the
    point (`CLOSEST_FIRST`); "most common": the reason most answers ended on (NO_SOLUTION counted once per target)."""
    P = code.shape[0]
    flat = code.reshape(P, -1)
    if rule == "closest":
        out = np.full(P, int(Code.NO_SOLUTION), np.int8)
        for c in reversed(CLOSEST_FIRST):
            out[np.any(flat == c, axis=1)] = c
        return out
    counts = np.stack([np.sum(flat == c, axis=1) for c in CLOSEST_FIRST], axis=1)
    counts[:, -1] = np.sum(code[:, :, 0] == Code.NO_SOLUTION, axis=1) if code.ndim == 3 else counts[:, -1]
    return np.asarray(CLOSEST_FIRST, np.int8)[np.argmax(counts, axis=1)]


def failure_rgb(codes) -> np.ndarray:
    codes = np.asarray(codes)
    out = np.full(codes.shape + (3,), 200, np.uint8)
    for c, rgb in FAILURE_COLORS.items():
        out[codes == int(c)] = rgb
    return out


def swatch(rgb) -> str:
    r, g, b = (int(v) for v in rgb)
    return (f"<span style='display:inline-block;width:0.8em;height:0.8em;border-radius:2px;vertical-align:-0.05em;"
            f"background:rgb({r},{g},{b});box-shadow:0 0 0 1px rgba(128,128,128,0.85)'></span>")


def label(code) -> str:
    return CODE_LABELS[Code(int(code))]


class ProtoViewer(ReachViewer):
    FOLDER = "Proposal"
    hide_stock = False  # True while the proposal's layer replaces the stock voxels

    def _redraw_workspace(self):
        super()._redraw_workspace()
        if self.hide_stock and self.overlay is not None:
            self.overlay.update(visible=False)

    def _build_scene(self):
        super()._build_scene()
        if self.result.arm_info["name"] == "ur5e_cell":  # draw the toy cell's obstacles so its codes have a visible cause
            from arms import CELL

            self.server.scene.add_box("/env/camera_box", color=(90, 90, 90), dimensions=tuple(2 * np.asarray(CELL.camera_half)),
                                      position=CELL.camera_center, opacity=0.35)
            self.server.scene.add_cylinder("/env/base_keep_out", radius=CELL.column_radius, height=CELL.column_top, color=(176, 30, 45),
                                           position=(0.0, 0.0, CELL.column_top / 2), opacity=0.18)

    def _build_gui(self):
        super()._build_gui()
        g = self.server.gui
        folder = g.add_folder(self.FOLDER, order=-80, expand_by_default=True)
        self._gui_handles.append(folder)
        with folder:
            self.build_extra(g)

    def build_extra(self, g):
        pass

    def _select(self, p: int):
        super()._select(p)
        self.on_point(p)

    def on_point(self, p: int):
        pass

    # ------------------------------------------------------------------ drawing helpers
    def voxels(self, name: str, positions: np.ndarray, colors: np.ndarray, scale: float = 0.8, opacity=None, on_click=None):
        """One batched cube mesh under /proposal/<name> (removed when empty); `on_click(i)` gets the instance index."""
        path = f"/proposal/{name}"
        if len(positions) == 0:
            self._remove(path)
            return None
        size = self.step * scale
        h = self.server.scene.add_batched_meshes_simple(
            path, CUBE_V * size, CUBE_F, batched_wxyzs=np.tile([1.0, 0.0, 0.0, 0.0], (len(positions), 1)),
            batched_positions=np.asarray(positions, np.float32), batched_colors=np.asarray(colors, np.uint8), lod="off", opacity=opacity)
        if on_click is not None:
            h.on_click(lambda e: on_click(int(e.instance_index)) if e.instance_index is not None else None)
        return h

    def hide_stock_map(self, hide: bool = True):
        self.hide_stock = hide
        if self.overlay is not None:
            self.overlay.update(visible=not hide)
            if hide:
                self.visible_index = np.zeros(0, int)


def cli(description: str, extra=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("arm", nargs="?", default="ur5e_cell")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--select", default=None, help="x,y,z: select the voxel nearest (the scripted twin of a click)")
    if extra:
        extra(ap)
    return ap.parse_args()


def load(name: str):
    return rr.load(OUT / name)


def serve(viewer: ReachViewer, select: str | None = None):
    """READY line, optional scripted selection, then block until killed."""
    if select:
        xyz = [float(v) for v in select.split(",")]
        p = nearest_point(viewer, xyz)
        viewer._select(p)
    viewer.run(block=False)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        viewer.stop()
        sys.exit(0)


def nearest_point(viewer, xyz) -> int:
    pos = viewer.reach.positions
    return int(np.argmin(np.linalg.norm(pos - np.asarray(xyz, float), axis=1)))
