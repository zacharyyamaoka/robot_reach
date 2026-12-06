"""Proposal 4 prototype: "Policy audit" in the real viewer. The points where the SOLVER found an answer but the POLICY
rejected every one, coloured by the rule that alone blocks them; per-rule switches and what-if sliders (widen the
joint limits, shrink the obstacles, scale the singular / torque thresholds) re-decide every answer instantly from the
stored margins, and the points that flip are drawn loud.

    uv run --project /home/bam/robot_reach --extra viz python docs/proposals/invalid_points/p4_policy_audit.py ur5e_cell \
        [--off collision,...] [--limit-deg 10] [--clear-cm 2] [--select x,y,z]

Reads out/invalid_points/<arm>/policy.trace.npz (compute.py): the one prototype that needs data a saved result does
not hold today.
"""

from __future__ import annotations

import time

import numpy as np

from base import ProtoViewer, cli, load, serve, swatch
from arms import OUT
from policy_trace import RULE_LABELS, RULES, PolicyTrace

# one colour per RULE (not per code): the audit is about rules
RULE_RGB = {"joint_limit": (0, 114, 178), "round_trip": (214, 51, 132), "posture": (176, 30, 45), "collision": (240, 110, 90),
            "torque": (230, 159, 0), "singular": (124, 77, 255), "several": (80, 80, 80)}
ADMIT_RGB, FLIP_IN_RGB, FLIP_OUT_RGB = (46, 160, 67), (0, 200, 120), (255, 0, 0)


class AuditViewer(ProtoViewer):
    FOLDER = "Policy audit"
    start = {"off": frozenset(), "limit_deg": 0.0, "clear_cm": 0.0, "singular": 1.0, "torque": 1.0}

    def build_extra(self, g):
        self.trace = PolicyTrace.load(OUT / self.result.arm_info["name"] / "policy.trace.npz")
        tr = self.trace
        self.base_admit = tr.admitted()
        self.solver = tr.solver_reached()
        self.blocking = tr.blocking_rule()
        fired = {r for r in RULES if r != "duplicate" and np.any(tr.failed & (1 << RULES.index(r)))}
        self.a_on = g.add_checkbox("Show audit", initial_value=True)
        self.a_md = g.add_markdown("")
        g.add_markdown("<small>**Rules** (untick = what if this rule did not exist)</small>")
        self.a_rules = {}
        for r in RULES:
            if r in fired:
                h = g.add_checkbox(RULE_LABELS[r], initial_value=r not in self.start["off"])
                h.on_update(lambda _e: self.draw_audit())
                self.a_rules[r] = h
        g.add_markdown("<small>**What if** (from the stored margins: nothing is re-solved)</small>")
        self.a_limit = g.add_slider("Joint limits wider by (°)", min=0.0, max=30.0, step=1.0, initial_value=self.start["limit_deg"])
        self.a_clear = None
        if np.isfinite(tr.clearance).any():
            self.a_clear = g.add_slider("Obstacles thinner by (cm)", min=0.0, max=10.0, step=0.5, initial_value=self.start["clear_cm"])
        self.a_sing = g.add_slider("Singular threshold ×", min=0.1, max=3.0, step=0.1, initial_value=self.start["singular"]) \
            if np.isfinite(tr.manip_ratio).any() else None
        self.a_torque = g.add_slider("Torque limits ×", min=0.5, max=2.0, step=0.05, initial_value=self.start["torque"]) \
            if np.isfinite(tr.torque_ratio).any() else None
        for h in (self.a_on, self.a_limit, self.a_clear, self.a_sing, self.a_torque):
            if h is not None:
                h.on_update(lambda _e: self.draw_audit())
        self.a_table = g.add_markdown("")
        self.draw_audit()

    def relax(self) -> dict:
        return {"limit_slack": np.deg2rad(float(self.a_limit.value)),
                "clearance_slack": 0.0 if self.a_clear is None else float(self.a_clear.value) / 100,
                "singular_scale": 1.0 if self.a_sing is None else 1.0 / float(self.a_sing.value),
                "torque_scale": 1.0 if self.a_torque is None else float(self.a_torque.value)}

    def draw_audit(self):
        on = bool(self.a_on.value)
        self.hide_stock_map(on)
        if not on:
            for n in ("blocked", "admitted", "flip_in", "flip_out"):
                self._remove(f"/proposal/{n}")
            return
        m, tr = self.reach, self.trace
        t = time.perf_counter()
        enabled = {r: bool(h.value) for r, h in self.a_rules.items()}
        now = tr.admitted(enabled, **self.relax())
        ms = 1000 * (time.perf_counter() - t)
        flip_in, flip_out = now & ~self.base_admit, ~now & self.base_admit
        blocked = self.solver & ~now
        # WHY re-judged per what-if: with a rule off, a point it used to share with another rule is now that other rule's alone
        self.blocking = tr.blocking_rule(enabled, **self.relax())
        names = [*(r for r in RULES), "several"]
        key = np.where(self.blocking == -2, len(RULES), self.blocking)
        rgb = np.array([RULE_RGB.get(names[k] if k >= 0 else "several", (80, 80, 80)) for k in key[blocked]], np.uint8).reshape(-1, 3)
        self._blocked = np.nonzero(blocked)[0]
        self.voxels("blocked", m.positions[self._blocked], rgb, 0.8, on_click=lambda i: self._select(int(self._blocked[i])))
        keep = np.nonzero(now & ~flip_in)[0]
        self.voxels("admitted", m.positions[keep], np.tile(ADMIT_RGB, (len(keep), 1)), 0.35, opacity=0.12)
        fi, fo = np.nonzero(flip_in)[0], np.nonzero(flip_out)[0]
        self._fi, self._fo = fi, fo
        self.voxels("flip_in", m.positions[fi], np.tile(FLIP_IN_RGB, (len(fi), 1)), 1.0, on_click=lambda i: self._select(int(self._fi[i])))
        self.voxels("flip_out", m.positions[fo], np.tile(FLIP_OUT_RGB, (len(fo), 1)), 1.0, on_click=lambda i: self._select(int(self._fo[i])))
        n_solver, n_base, n_now = int(self.solver.sum()), int(self.base_admit.sum()), int(now.sum())
        self.a_md.content = (
            f"<small>solver found an answer at **{n_solver:,}** points · policy admits **{n_now:,}** "
            f"(today {n_base:,}{'' if n_now == n_base else f', {n_now - n_base:+,}'}) · re-decided {len(tr.flat):,} answers in {ms:.0f} ms<br>"
            f"{swatch(FLIP_IN_RGB)} would become reachable {len(fi):,} · {swatch(FLIP_OUT_RGB)} would be lost {len(fo):,} · "
            f"{swatch(ADMIT_RGB)} admitted (faint)</small>")
        rows = []
        answers_ok = tr.solver_code == 0
        final = tr.final_codes(enabled, **self.relax())
        for i, r in enumerate(RULES):
            if r not in self.a_rules:
                continue
            fails = int(np.sum(answers_ok & ((tr.what_if(**self.relax()) & (1 << i)) > 0)))
            first = int(np.sum(answers_ok & (final == {"joint_limit": 2, "torque": 5, "singular": 3}.get(r, -99)))) if r in ("joint_limit", "torque", "singular") \
                else int(np.sum(answers_ok & np.isin(final, (4, 8, 9)))) if r == "collision" else 0
            sole = int(np.sum(self.blocking[blocked] == i))
            rows.append(f"{swatch(RULE_RGB[r])} **{RULE_LABELS[r]}** · fails {fails:,} answers · reported first on {first:,} · "
                        f"sole blocker of {sole:,} pts")
        sev = int(np.sum(self.blocking[blocked] == -2))
        rows.append(f"{swatch(RULE_RGB['several'])} **several rules together** · {sev:,} pts")
        self.a_table.content = "<small>" + "<br>".join(rows) + "</small>"


def main():
    args = cli(__doc__, lambda ap: (ap.add_argument("--off", default=""), ap.add_argument("--limit-deg", type=float, default=0.0),
                                    ap.add_argument("--clear-cm", type=float, default=0.0), ap.add_argument("--singular", type=float, default=1.0),
                                    ap.add_argument("--torque", type=float, default=1.0)))
    AuditViewer.start = {"off": frozenset(o for o in args.off.split(",") if o), "limit_deg": args.limit_deg, "clear_cm": args.clear_cm,
                         "singular": args.singular, "torque": args.torque}
    serve(AuditViewer(load(args.arm)), args.select)


if __name__ == "__main__":
    main()
