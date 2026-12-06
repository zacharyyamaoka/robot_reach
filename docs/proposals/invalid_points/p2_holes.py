"""Proposal 2 prototype: "Holes" in the real viewer. The unreachable points the workspace ENCLOSES (flood fill from
outside the grid), each hole numbered, coloured by why it is empty, inside a see-through shell of the workspace.

    uv run --project /home/bam/robot_reach --extra viz --with scipy python docs/proposals/invalid_points/p2_holes.py ur5e_cell \
        [--level reachable|four_dof|hemisphere|dexterous] [--kind "3-D voids"|"holes per layer"] [--select x,y,z]

Reads only the saved `ReachMap` (its masks and codes); `holes.find_holes` is ~40 lines of scipy.ndimage.label.
"""

from __future__ import annotations

import numpy as np

from robot_reach.blobs import voxel_surface
from robot_reach.codes import LEVEL_NAMES

from base import FAILURE_COLORS, ProtoViewer, cli, dominant_failure, failure_rgb, label, load, serve, swatch
from holes import find_holes

LEVELS = {"reachable": 3, "four_dof": 4, "hemisphere": 5, "dexterous": 6}
KINDS = ("3-D voids", "holes per layer")
HOLE_RGB = (204, 0, 153)  # one loud colour for "enclosed": the reason colours go on the table rows and on click


class HolesViewer(ProtoViewer):
    FOLDER = "Holes"
    start = {"level": "reachable", "kind": "3-D voids", "by_reason": False}

    def build_extra(self, g):
        levels = tuple(k for k in LEVELS if self.reach.task != "position" or k == "reachable")
        self.h_on = g.add_checkbox("Show holes", initial_value=True)
        self.h_level = g.add_dropdown("Holes in", levels, initial_value=self.start["level"],
                                      hint="the workspace whose enclosed gaps you want")
        self.h_kind = g.add_dropdown("Hole kind", KINDS, initial_value=self.start["kind"],
                                     hint="3-D voids: no path to outside in any direction. per layer: enclosed within its own z layer (a belt, a table)")
        self.h_reason = g.add_checkbox("Colour holes by reason", initial_value=self.start["by_reason"])
        self.h_md = g.add_markdown("")
        for h in (self.h_on, self.h_level, self.h_kind, self.h_reason):
            h.on_update(lambda _e: self.draw_holes())
        self.draw_holes()

    def draw_holes(self):
        on = bool(self.h_on.value)
        self.hide_stock_map(on)
        if not on:
            for n in ("holes", "shell"):
                self._remove(f"/proposal/{n}")
            self.h_md.content = ""
            return
        m, kind = self.reach, self.h_level.value
        inside = m.workspace(kind)
        h = find_holes(m.positions, self.step, inside)
        mask, lab = (h.void, h.void_label) if self.h_kind.value == KINDS[0] else (h.slice_hole, h.slice_label)
        idx = np.nonzero(mask)[0]
        reason = dominant_failure(m.code[idx]) if len(idx) else np.zeros(0, np.int8)
        rgb = failure_rgb(reason) if self.h_reason.value else np.tile(HOLE_RGB, (len(idx), 1))
        self._hole_idx = idx
        self.voxels("holes", m.positions[idx], rgb, 1.0, on_click=lambda i: self._select(int(self._hole_idx[i])))
        v, f = voxel_surface(m.positions[inside], self.step)
        if len(f):
            self.server.scene.add_mesh_simple("/proposal/shell", v.astype(np.float32), f, color=(46, 160, 67), opacity=0.12,
                                              side="double", flat_shading=True)
        rows = []
        for k in np.unique(lab[idx]):
            pts = np.nonzero(lab == k)[0]
            c = m.positions[pts].mean(0)
            why = dominant_failure(m.code[pts])
            vals, counts = np.unique(why, return_counts=True)
            top = vals[np.argmax(counts)]
            rows.append((len(pts), c, top))
        rows.sort(key=lambda r: -r[0])
        table = "<br>".join(f"**#{i + 1}** · {n} pt{'s' if n > 1 else ''} · ({c[0]:+.2f}, {c[1]:+.2f}, {c[2]:+.2f}) m · "
                            f"{swatch(FAILURE_COLORS.get(top, (200, 200, 200)))} {label(top)}"
                            for i, (n, c, top) in enumerate(rows[:8]))
        more = f"<br>… {len(rows) - 8} more" if len(rows) > 8 else ""
        name = LEVEL_NAMES[LEVELS[kind]]
        self.h_md.content = (
            f"<small>**{len(rows)}** {self.h_kind.value} in the **{name}** workspace ({int(inside.sum()):,} points) · "
            f"{len(idx)} enclosed grid points<br>"
            + (f"{table}{more}" if rows else "no holes")
            + "<br>green shell: the workspace surface (see-through). Click a hole voxel to inspect it.</small>")


def main():
    args = cli(__doc__, lambda ap: (ap.add_argument("--level", default="reachable", choices=tuple(LEVELS)),
                                    ap.add_argument("--kind", default=KINDS[0], choices=KINDS),
                                    ap.add_argument("--by-reason", action="store_true")))
    HolesViewer.start = {"level": args.level, "kind": args.kind, "by_reason": args.by_reason}
    serve(HolesViewer(load(args.arm)), args.select)


if __name__ == "__main__":
    main()
