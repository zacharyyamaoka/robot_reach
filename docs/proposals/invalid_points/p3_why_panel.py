"""Proposal 3 prototype: "Why not here?" in the real viewer. Click ANY voxel (working or not): the panel shows every
(orientation x IK slot) code at that point as one picture, and the rejected answers closest to working, one at a time,
drawn as a red ghost arm with the violated joint / the contact points marked and the margin in words.

    uv run --project /home/bam/robot_reach --extra viz python docs/proposals/invalid_points/p3_why_panel.py ur5e_cell \
        --select 0.35,0.3,0.45 [--answer 1]

WHY no storage: the rejected joints are re-solved live for the one clicked point (132 targets: milliseconds) with the
same checks `reach_map` runs, every rule evaluated (policy_trace.PolicyTrace on a one-point map). The live codes are
checked against the saved map's codes for that point and the panel says if they ever disagree.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from robot_reach.codes import Code
from robot_reach.reach import reach_map

from base import FAILURE_COLORS, ProtoViewer, cli, label, load, serve, swatch
from policy_trace import BIT, RULE_LABELS, RULES, PolicyTrace

GHOST_RGB = (220, 53, 69)
OK_RGB = (46, 160, 67)


def code_grid_rgb(code_po_s: np.ndarray, roll: np.ndarray) -> tuple[np.ndarray, int]:
    """(O, S) codes -> (rows, cols, 3) image: one row per approach direction, columns = roll x slot. Returns n_rolls."""
    O, S = code_po_s.shape
    n_rolls = len(np.unique(np.round(roll, 6)))
    if O % n_rolls:
        n_rolls = 1
    rgb = np.full((O, S, 3), 255, np.uint8)
    for c, col in FAILURE_COLORS.items():
        rgb[code_po_s == int(c)] = col
    rgb[code_po_s == Code.OK] = OK_RGB
    return rgb.reshape(O // n_rolls, n_rolls * S, 3), n_rolls


def grid_figure(code_po_s, orientations, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    img, n_rolls = code_grid_rgb(code_po_s, orientations.roll)
    S = code_po_s.shape[1]
    tilt = np.rad2deg(orientations.tilt[::n_rolls])
    fig, ax = plt.subplots(figsize=(4.0, 0.5 + 0.15 * len(img) + 0.8), dpi=130)
    ax.imshow(img, aspect="auto", interpolation="nearest")
    for k in range(1, n_rolls):
        ax.axvline(k * S - 0.5, color="white", lw=1.5)
    ax.set_yticks(range(len(img)), [f"{t:.0f}°" for t in tilt], fontsize=6)
    ax.set_xticks([k * S + (S - 1) / 2 for k in range(n_rolls)],
                  [f"roll {np.rad2deg(r):.0f}°" for r in orientations.roll[:n_rolls]], fontsize=7)
    ax.set_ylabel("approach direction (tilt from straight down)", fontsize=7)
    ax.set_title(title, fontsize=8, loc="left")
    present = [c for c in np.unique(code_po_s) if c not in (Code.PAD,)]
    handles = [Patch(facecolor=np.array(OK_RGB if c == Code.OK else FAILURE_COLORS[Code(int(c))]) / 255, label=label(c)) for c in present]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06 - 0.25 / max(1, len(img) / 10)), ncol=3, fontsize=6, frameon=False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return out


def joint_points(arm, q) -> np.ndarray:
    """(dof, 3) where each joint sits, to mark the one past its limit."""
    axes = arm.meta.get("joint_axes")
    if callable(axes):
        return np.asarray(axes(q[None])[1][0])
    chain = arm.chain(q[None])[0]
    if arm.name == "five_bar":
        return chain[[0, 4]]
    return chain[: arm.dof]


def margin_lines(arm, row, trace, cell_clearance=None, floor_z=None) -> list[str]:
    """Every rule this answer fails, in words, with its margin (all of them, not only the first)."""
    out = []
    q = trace.q[row].astype(float)
    f = int(trace.failed[row])
    if f & BIT["joint_limit"]:
        j = int(trace.limit_joint[row])
        lo, hi = np.rad2deg(arm.lower[j]), np.rad2deg(arm.upper[j])
        v = np.rad2deg(q[j])
        side, lim = ("+", hi) if v > hi else ("−", lo)
        out.append(f"**joint limit**: {arm.joint_names[j]} (J{j + 1}) at {v:+.1f}° — {abs(v - lim):.1f}° past its {side}{abs(lim):.0f}° limit")
    if f & BIT["round_trip"]:
        out.append(f"**FK(IK) round trip**: {1000 * trace.pos_err[row]:.2f} mm / {np.rad2deg(trace.rot_err[row]):.2f}° off the target")
    if f & BIT["posture"]:
        out.append(f"**FK's own code**: {label(trace.fk_code[row])}")
    if f & BIT["collision"]:
        parts = [label(trace.collision_code[row]) if trace.collision_code[row] != Code.PAD else "collision"]
        if cell_clearance is not None:
            cam, col = cell_clearance(arm, q[None])
            if cam[0] < 0:
                parts.append(f"camera box {100 * -cam[0]:.1f} cm inside")
            if col[0] < 0:
                parts.append(f"wrist {100 * -col[0]:.1f} cm inside the base keep-out")
        if floor_z is not None:
            z = arm.chain(q[None])[0, 1:, 2].min() - floor_z
            if z < 0:
                parts.append(f"{100 * -z:.1f} cm below the floor")
        out.append("**collision**: " + " · ".join(parts))
    if f & BIT["torque"]:
        j = int(trace.torque_joint[row])
        over = 100 * (float(trace.torque_ratio[row]) - 1)
        out.append(f"**torque**: {arm.joint_names[j]} (J{j + 1}) needs {over:.1f} % more than its "
                   f"{arm.torque_limits[j]:g} N·m limit")
    if f & BIT["singular"]:
        own = " (the mechanism's own test)" if trace.own_singular[row] else ""
        mr = trace.manip_ratio[row]
        out.append(f"**singular**{own}: manipulability {mr:.2f}× the threshold" if np.isfinite(mr) else f"**singular**{own}")
    return out


def closeness(trace, rows) -> np.ndarray:
    """Sort key: fewer failing rules first, then the smaller violation (rad, 10 x m, ratios) - 'closest to working'."""
    f = trace.failed[rows] & ~np.uint8(BIT["duplicate"])
    n = np.array([bin(int(v)).count("1") for v in f])
    viol = np.zeros(len(rows))
    viol += np.where(f & BIT["joint_limit"], -trace.limit_margin[rows], 0)
    viol += np.where(f & BIT["collision"], np.nan_to_num(-trace.clearance[rows] * 10, nan=1.0), 0)
    viol += np.where(f & BIT["singular"], np.nan_to_num(1 - trace.manip_ratio[rows], nan=1.0), 0)
    viol += np.where(f & BIT["torque"], np.nan_to_num(trace.torque_ratio[rows] - 1, nan=1.0), 0)
    return np.lexsort((viol, n))


class WhyViewer(ProtoViewer):
    FOLDER = "Why not here?"
    start_answer = 1

    def build_extra(self, g):
        self.w_md = g.add_markdown("<small>Click any voxel — the empty ones too.</small>")
        self.w_img = g.add_image(np.full((10, 10, 3), 255, np.uint8), format="png")
        self.w_ans = g.add_slider("Rejected answer", min=1, max=2, step=1, initial_value=1, disabled=True)
        self.w_ghost = g.add_checkbox("Ghost arm", initial_value=True)
        self.w_hide = g.add_checkbox("Hide the map while inspecting", initial_value=True,
                                     hint="the arm sits inside the workspace; the voxels hide it even dimmed")
        self.w_hide.on_update(lambda _e: self.hide_stock_map(bool(self.w_hide.value) and self.sel_point is not None))
        self.w_ans_md = g.add_markdown("")
        self.w_ans.on_update(lambda _e: self.show_answer())
        self.w_ghost.on_update(lambda _e: self.show_answer())
        self.w_trace = None

    def on_point(self, p: int):
        arm, m, cfg = self.arm, self.reach, self.result.config
        self.hide_stock_map(bool(self.w_hide.value))
        self.voxels("picked", m.positions[p:p + 1], np.array([[255, 196, 0]]), 1.0, opacity=0.35)
        t = time.perf_counter()
        one = reach_map(arm, m.positions[p:p + 1], m.orientations, floor_z=cfg.get("floor_z"), singular_tol=cfg.get("singular_tol") or 0.0,
                        w_ref=cfg.get("w_ref"))
        clearance = None
        if arm.name == "ur5e_cell":
            from arms import CELL

            self._cell = CELL.clearance
            clearance = lambda a, q: np.minimum(*CELL.clearance(a, q))  # noqa: E731
        else:
            self._cell = None
        tr = PolicyTrace.compute(SimpleNamespace(arm=arm, reach=one, config=cfg), clearance_fn=clearance)
        ms = 1000 * (time.perf_counter() - t)
        saved = m.code[p]
        live = one.code[0]
        agree = live.shape == saved.shape and bool(np.all(live == saved))
        rejected = np.nonzero((tr.solver_code == Code.OK) & (tr.final_codes() != Code.OK) & (tr.final_codes() != Code.PAD))[0]
        self.w_trace, self.w_rows = tr, rejected[closeness(tr, rejected)]
        x, y, z = m.positions[p]
        title = f"({x:+.2f}, {y:+.2f}, {z:+.2f}) m: every orientation × IK slot"
        self.w_img.image = grid_figure(saved, m.orientations, title)
        counts = {int(c): int(n) for c, n in zip(*np.unique(saved[saved != Code.PAD], return_counts=True))}
        legend = " · ".join(f"{swatch(OK_RGB if c == 0 else FAILURE_COLORS[Code(c)])} {label(c)} {n}" for c, n in sorted(counts.items()))
        # every rule, not first-fail-wins: how many rejected answers fail each
        per_rule = {r: int(np.sum((tr.failed[rejected] & BIT[r]) > 0)) for r in RULES if r != "duplicate"}
        rules = " · ".join(f"{RULE_LABELS[r]} {n}" for r, n in per_rule.items() if n)
        self.w_md.content = (f"<small>{legend}<br>**{len(rejected)}** answers the solver found and the policy rejected"
                             + (f"; every rule they fail: {rules}" if rules else "")
                             + f"<br>re-solved live in {ms:.0f} ms · {'matches the saved map' if agree else '**DIFFERS from the saved map**'}</small>")
        self.w_ans.max = max(2, len(rejected))
        self.w_ans.value = min(max(1, self.start_answer), max(1, len(rejected)))
        self.w_ans.disabled = len(rejected) < 2
        self.show_answer()

    def _clear_selection(self):
        super()._clear_selection()
        self.w_trace = None
        self._remove("/proposal/picked")
        self.hide_stock_map(False)
        self.show_answer()

    def show_answer(self):
        tr = self.w_trace
        for n in ("ghost", "ghost_joint", "ghost_contacts"):
            self._remove(f"/proposal/{n}")
        if tr is None or not len(self.w_rows):
            self.w_ans_md.content = "" if tr is None else "<small>_No rejected answers here: the solver found none, or all work._</small>"
            return
        k = min(int(self.w_ans.value), len(self.w_rows)) - 1
        row = int(self.w_rows[k])
        arm, m = self.arm, self.reach
        P, O, S = tr.shape
        o, slot = (int(tr.flat[row]) // S) % O, int(tr.flat[row]) % S
        q = tr.q[row].astype(float)
        final = Code(int(tr.final_codes()[row]))
        lines = margin_lines(arm, row, tr, self._cell, self.result.config.get("floor_z"))
        tilt, roll = np.rad2deg(m.orientations.tilt[o]), np.rad2deg(m.orientations.roll[o])
        self.w_ans_md.content = (
            f"<small>**{k + 1} / {len(self.w_rows)}** (closest to working first) · orientation #{o + 1}: tilt {tilt:.0f}°, roll {roll:.0f}° · "
            f"IK slot {slot + 1}<br>the map says: {swatch(FAILURE_COLORS.get(final, (200, 200, 200)))} **{label(final)}** (first rule that fails)<br>"
            + "<br>".join(lines) + f"<br>q = {', '.join(f'{v:+.1f}' for v in np.rad2deg(q))}°</small>")
        if not self.w_ghost.value:
            return
        chain = arm.chain(q[None])[0]
        segs = np.stack([chain[:-1], chain[1:]], 1)
        segs = segs[np.all(np.isfinite(segs.reshape(len(segs), -1)), axis=1)]
        s = self.server.scene
        thick = max(0.008, self.extent * 0.02)
        s.add_line_segments("/proposal/ghost", segs.astype(np.float32), np.array(GHOST_RGB, np.uint8), thickness=thick)
        if tr.failed[row] & BIT["joint_limit"]:
            j = int(tr.limit_joint[row])
            s.add_icosphere("/proposal/ghost_joint", radius=thick * 2.2, color=(0, 114, 178), position=tuple(joint_points(arm, q)[j]))
        if tr.failed[row] & BIT["collision"]:
            pts = chain[1:]
            hit = np.zeros(len(pts), bool)
            if self.result.config.get("floor_z") is not None:
                hit |= pts[:, 2] < self.result.config["floor_z"]
            if self._cell is not None:
                from arms import CELL

                dense, seg = CELL.points(arm, q[None])  # the same densified skeleton the adapter checks
                pts = dense[0]
                hit = pts[:, 2] < self.result.config["floor_z"] if self.result.config.get("floor_z") is not None else np.zeros(len(pts), bool)
                c, h = np.asarray(CELL.camera_center), np.asarray(CELL.camera_half)
                hit |= np.all(np.abs(pts - c) <= h, axis=1) & (seg >= 1)
                # the keep-out column applies to the wrist only (ToyCell.clearance), not the upper arm standing in it
                hit |= (np.hypot(pts[:, 0], pts[:, 1]) < CELL.column_radius) & (pts[:, 2] < CELL.column_top) & (seg >= CELL.wrist_from)
            if hit.any():
                s.add_point_cloud("/proposal/ghost_contacts", pts[hit].astype(np.float32), np.array((255, 0, 0), np.uint8),
                                  point_size=thick * 0.9, point_shape="circle")


def main():
    args = cli(__doc__, lambda ap: ap.add_argument("--answer", type=int, default=1))
    WhyViewer.start_answer = args.answer
    serve(WhyViewer(load(args.arm)), args.select)


if __name__ == "__main__":
    main()
