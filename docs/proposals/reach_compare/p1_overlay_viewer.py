"""Proposal 1 prototype: N robots in ONE viser scene, each a translucent voxel-surface shell (marching cubes over its
own voxels, so concave holes stay holes), a transform gizmo on each base, and ONE Workspace drop-down that switches
every robot's level in lock step. Optional: cutaway (hide the y > 0 half of every shell) and a section plane whose
per-robot outlines are drawn as lines.

    uv run --project /home/bam/robot_reach --extra viz --with scikit-image --with scipy \
        python docs/proposals/reach_compare/p1_overlay_viewer.py ur3e ur5e ur10e [--pose ur10e=1.6,0,0] [--port 0]

Prints `READY http://127.0.0.1:<port>/`. Ctrl-C stops it.

WHY the shell lives in each robot's BASE frame, parented to its gizmo: dragging a robot moves its shell with no
recompute. Only the section outline (a world plane) is recomputed, on gizmo release, by `Fleet.occupancy`.
"""

from __future__ import annotations

import argparse
import threading
import time

import numpy as np
import viser
from skimage.measure import find_contours, marching_cubes

from arms import COLORS, LEVEL_LABELS, LEVELS, rgb
from core import Fleet
from robot_reach.placement import pose_matrix


def shell(grid, level: str, cut_y: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """(vertices (V, 3) in the base frame, faces (F, 3)): the iso-surface at 0.5 of the level's voxel occupancy."""
    ijk = np.rint((grid.positions - grid._origin) / grid.step).astype(int)
    vol = np.zeros(tuple(ijk.max(0) + 3), np.float32)  # +1 pad each side so the surface closes
    on = grid.mask(level)
    if on.sum() < 2:
        return None
    vol[ijk[on, 0] + 1, ijk[on, 1] + 1, ijk[on, 2] + 1] = 1.0
    verts, faces, _, _ = marching_cubes(vol, 0.5, spacing=(grid.step,) * 3)
    verts = verts + grid._origin - grid.step
    if cut_y:
        # WHY drop faces, not voxels: removing the y > 0 voxels would cap the cut and hide the shells inside;
        # dropping the surface's y > 0 faces leaves it open, so you look into it and see the smaller robots' shells
        keep = verts[faces].mean(axis=1)[:, 1] <= 0.0
        faces = faces[keep]
    return verts, faces.astype(np.uint32)


def wxyz_of(R: np.ndarray) -> np.ndarray:
    import viser.transforms as tf

    return tf.SO3.from_matrix(R).wxyz


class OverlayViewer:
    def __init__(self, fleet: Fleet, port: int):
        self.fleet = fleet
        self.server = viser.ViserServer(host="127.0.0.1", port=port)
        self.server.gui.configure_theme(control_layout="fixed", control_width="medium")
        self.lock = threading.Lock()
        s = self.server
        self.level = s.gui.add_dropdown("Workspace", LEVELS, initial_value="reachable")
        self.cut = s.gui.add_checkbox("Cutaway (hide y > 0)", True)
        self.section = s.gui.add_checkbox("Section outline at y = 0", False)
        self.gizmos = s.gui.add_checkbox("Gizmos", True)
        self.show = {n: s.gui.add_checkbox(f"Show {fleet.label(n)}", True) for n in fleet.names}
        self.table = s.gui.add_markdown("")
        self.frames, self.controls = {}, {}
        for n in fleet.names:
            T = pose_matrix(fleet.pose[n])
            self.controls[n] = s.scene.add_transform_controls(f"/gizmo/{n}", scale=0.25, position=T[:3, 3], wxyz=wxyz_of(T[:3, :3]),
                                                              depth_test=False)
            self.controls[n].on_update(lambda _e, n=n: self._moved(n))
            self._draw_arm(n)
        for h in (self.level, self.cut, self.section, *self.show.values()):
            h.on_update(lambda _e: self.redraw())
        self.gizmos.on_update(lambda _e: [setattr(c, "visible", self.gizmos.value) for c in self.controls.values()])
        s.scene.add_grid("/floor", width=4, height=4, cell_size=0.25, plane="xy")
        # WHY the camera on the +y side: the cutaway removes y > 0, so that is the side you look into the shells from
        reach = max(float(np.linalg.norm(g.positions[g.mask("reachable")], axis=1).max()) for g in fleet.grids.values())
        centre = np.mean([fleet.pose[n][:3] for n in fleet.names], axis=0)

        @s.on_client_connect
        def _(client):
            client.camera.position = tuple(centre + np.array((0.75, 1.9, 0.9)) * reach)
            client.camera.look_at = tuple(centre + np.array((0.0, 0.0, 0.1)))
        self.redraw()

    def _draw_arm(self, n: str):
        r = self.fleet.results[n]
        from robot_reach.analyze import rebuild

        arm = rebuild(r.arm_info)
        home = np.atleast_2d(np.asarray(arm.meta.get("home"), float))
        pts = arm.skeleton(home)[0]
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        self.server.scene.add_line_segments(f"/gizmo/{n}/arm", segs, colors=rgb(n), line_width=5.0)
        # labels stacked under the base, so robots sharing the origin do not hide each other's name
        k = self.fleet.names.index(n)
        self.server.scene.add_label(f"/gizmo/{n}/label", self.fleet.label(n), position=(0.0, 0.0, -0.10 - 0.09 * k))

    def _moved(self, n: str):
        c = self.controls[n]
        import viser.transforms as tf

        rpy = tf.SO3(np.asarray(c.wxyz)).as_rpy_radians()
        self.fleet.pose[n] = (*np.asarray(c.position, float), rpy.roll, rpy.pitch, rpy.yaw)
        if self.section.value:
            self._section()
        self._numbers()

    def redraw(self):
        with self.lock:
            lv = self.level.value
            for n in self.fleet.names:
                name = f"/gizmo/{n}/shell"
                try:
                    self.server.scene.remove_by_name(name)
                except Exception:
                    pass
                if not self.show[n].value:
                    continue
                mesh = shell(self.fleet.grids[n], lv, self.cut.value)
                if mesh is not None:
                    # WHY fainter with the section on: the outlines are the answer then, the shells only context
                    # WHY smaller = more opaque: the inner shells are seen through the outer ones
                    rank = sorted(self.fleet.names, key=lambda m: self.fleet.volume_m3("reachable")[m]).index(n)
                    alpha = 0.12 if self.section.value else (0.85, 0.5, 0.3, 0.25)[min(rank, 3)]
                    self.server.scene.add_mesh_simple(name, mesh[0], mesh[1], color=rgb(n), opacity=alpha,
                                                      flat_shading=False, side="double")
            self._section()
            self._numbers()

    def _section(self):
        try:
            self.server.scene.remove_by_name("/section")
        except Exception:
            pass
        if not self.section.value:
            return
        lo, shape = self.fleet.lattice_shape()
        xs = lo[0] + np.arange(shape[0]) * self.fleet.step
        zs = lo[2] + np.arange(shape[2]) * self.fleet.step
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        plane = np.column_stack([X.ravel(), np.zeros(X.size), Z.ravel()])
        occ = self.fleet.occupancy(self.level.value, plane)
        for n in self.fleet.names:
            if not self.show[n].value:
                continue
            img = np.pad(occ[n].reshape(X.shape).astype(float), 1)
            segs = []
            for c in find_contours(img, 0.5):
                x = xs[0] + (c[:, 0] - 1) * self.fleet.step
                z = zs[0] + (c[:, 1] - 1) * self.fleet.step
                p = np.column_stack([x, np.full(len(x), -0.002), z])
                segs.append(np.stack([p[:-1], p[1:]], axis=1))
            if segs:
                self.server.scene.add_line_segments(f"/section/{n}", np.concatenate(segs), colors=rgb(n), line_width=4.0)

    def _numbers(self):
        lv = self.level.value
        vol = self.fleet.volume_m3(lv)
        rows = "\n".join(f"| {self.fleet.label(n)} | {vol[n]:.2f} | "
                         f"{', '.join(f'{v:+.2f}' for v in self.fleet.pose[n][:3])} |" for n in self.fleet.names)
        self.table.content = (f"**{LEVEL_LABELS[lv]}**: every robot switches together.\n\n"
                              f"| robot | volume m³ | base x, y, z m |\n|---|---|---|\n{rows}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--pose", action="append", default=[], help="name=x,y,z[,roll,pitch,yaw] (m, deg)")
    a = ap.parse_args(argv)
    fleet = Fleet.load(a.names)
    for spec in a.pose:
        n, vals = spec.split("=")
        v = [float(x) for x in vals.split(",")] + [0.0] * 6
        fleet.pose[n] = (*v[:3], *np.radians(v[3:6]))
    viewer = OverlayViewer(fleet, a.port)
    print(f"READY http://127.0.0.1:{viewer.server.get_port()}/", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
