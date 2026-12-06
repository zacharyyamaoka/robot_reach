"""Proposal 1 prototype: a "Failures" layer in the real viewer. Every point that does NOT work is a voxel coloured by
its reason, with a legend row per reason (count, click to hide), the working map kept as a faint ghost for context.

    uv run --project /home/bam/robot_reach --extra viz python docs/proposals/invalid_points/p1_failure_layer.py ur5e_cell \
        [--points unreachable|partial] [--rule closest|"most common"] [--hide JOINT_LIMIT,...] [--select x,y,z]

Prints `READY http://127.0.0.1:<port>/`.

Reads only the saved `ReachMap.code` (P, O, S): no new analysis, no new storage. "partial" also shows reachable
points that lose some orientations, coloured by why those orientations fail.
"""

from __future__ import annotations

import numpy as np

from robot_reach.codes import Code

from base import FAILURE_COLORS, ProtoViewer, cli, dominant_failure, failure_rgb, label, load, serve, swatch

POINTS = ("unreachable", "partial")
RULE = ("closest", "most common")


class FailureViewer(ProtoViewer):
    FOLDER = "Failures"
    start = {"points": "unreachable", "rule": "closest", "hidden": frozenset()}

    def build_extra(self, g):
        self.f_on = g.add_checkbox("Show failures", initial_value=True,
                                   hint="Replace the workspace voxels by the points that do NOT work, coloured by why")
        self.f_points = g.add_dropdown("Failing points", POINTS, initial_value=self.start["points"],
                                       hint="unreachable: no orientation works. partial: also reachable points that lose orientations")
        self.f_rule = g.add_dropdown("Reason shown", RULE, initial_value=self.start["rule"],
                                     hint="closest: the reason nearest to working (fix it and the point comes back). most common: the reason most answers hit")
        self.f_md = g.add_markdown("")
        self.f_hidden = set(self.start["hidden"])
        self.f_rows = {}
        codes = [c for c in FAILURE_COLORS if c != Code.EXCLUDED]
        for c in codes:
            h = g.add_checkbox(f"{label(c)}", initial_value=c.name not in self.f_hidden)
            h.on_update(lambda e, c=c: self._toggle(c, e.target.value))
            self.f_rows[c] = h
        self.f_note = g.add_markdown("")
        for h in (self.f_on, self.f_points, self.f_rule):
            h.on_update(lambda _e: self.draw_failures())
        self.draw_failures()

    def _toggle(self, c, on):
        (self.f_hidden.discard if on else self.f_hidden.add)(c.name)
        self.draw_failures()

    def failing(self):
        """(idx (n,), reason (n,)) the points shown and the reason each is coloured by."""
        m = self.reach
        works = m.valid_mask  # (P, O)
        if self.f_points.value == "unreachable":
            idx = np.nonzero(~works.any(axis=1))[0]
            return idx, dominant_failure(m.code[idx], self.f_rule.value)
        idx = np.nonzero(~works.all(axis=1))[0]
        code = m.code[idx].copy()
        code[works[idx]] = Code.PAD  # judge only the orientations that fail there
        return idx, dominant_failure(code, self.f_rule.value)

    def draw_failures(self):
        on = bool(self.f_on.value)
        self.hide_stock_map(on)
        if not on:
            for n in ("failures", "ghost"):
                self._remove(f"/proposal/{n}")
            self.f_md.content = ""
            return
        m = self.reach
        idx, reason = self.failing()
        counts = {int(c): int(n) for c, n in zip(*np.unique(reason, return_counts=True))}
        for c, h in self.f_rows.items():
            n = counts.get(int(c), 0)
            h.visible = n > 0
            h.label = f"{label(c)} · {n:,}"
        keep = ~np.isin(reason, [int(Code[n]) for n in self.f_hidden])
        self._shown = idx[keep]
        # WHY NO_SOLUTION small: it is the arm's outside (nothing to fix); the policy reasons are what you came for
        empty = reason[keep] == Code.NO_SOLUTION
        pos, rgb = m.positions[self._shown], failure_rgb(reason[keep])
        self._full, self._empty = self._shown[~empty], self._shown[empty]
        self.voxels("failures", pos[~empty], rgb[~empty], 0.85, on_click=lambda i: self._select(int(self._full[i])))
        self.voxels("failures_empty", pos[empty], rgb[empty], 0.3, opacity=0.5, on_click=lambda i: self._select(int(self._empty[i])))
        ok = np.nonzero(m.valid_mask.any(axis=1))[0]
        self.voxels("ghost", m.positions[ok], np.tile([46, 160, 67], (len(ok), 1)), 0.35, opacity=0.12)
        legend = " ".join(f"{swatch(FAILURE_COLORS[Code(c)])} {label(c)} {n:,}" for c, n in sorted(counts.items(), key=lambda kv: -kv[1]))
        what = "with no working orientation" if self.f_points.value == "unreachable" else "with at least one failing orientation"
        self.f_md.content = (f"<small>**{len(idx):,}** of {m.n_positions:,} grid points {what} · "
                             f"reason = {self.f_rule.value}<br>{legend}<br>faint green: the points that work</small>")
        self.f_note.content = "<small>Untick a reason to hide it. Click a voxel: the stock Selected point panel follows.</small>"


def main():
    args = cli(__doc__, lambda ap: (ap.add_argument("--points", default="unreachable", choices=POINTS),
                                    ap.add_argument("--rule", default="closest", choices=RULE),
                                    ap.add_argument("--hide", default="")))
    FailureViewer.start = {"points": args.points, "rule": args.rule, "hidden": frozenset(h for h in args.hide.split(",") if h)}
    viewer = FailureViewer(load(args.arm))
    serve(viewer, args.select)


if __name__ == "__main__":
    main()
