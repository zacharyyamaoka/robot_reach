"""Static figures from the policy traces (compute.py), for the measurement section and proposal 4.

    uv run --project /home/bam/robot_reach --extra viz --with scipy python docs/proposals/invalid_points/audit_figures.py OUT_DIR

- hidden: per rule, answers that FAIL it (every rule checked) vs answers the saved map REPORTS it for (first fail wins).
- flips: points the policy admits as one threshold is relaxed (joint limits, obstacle clearance, singular, torque).
- near-miss: how far past its limit each rejected-by-one-rule answer is (a policy that rejects by a hair is worth a look).
- solver-hidden: the five-bar solver's own assembly-mode filter, which returns NO_SOLUTION for answers it computed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from robot_reach.codes import Code

from arms import LABELS, OUT
from base import load
from policy_trace import BIT, RULE_LABELS, RULES, PolicyTrace

NAMES = ("ur5e_cell", "shoulder3", "five_bar")
ARM_RGB = {"ur5e_cell": "#0072B2", "shoulder3": "#CC79A7", "five_bar": "#009E73"}
RULE_RGB = {"joint_limit": "#0072B2", "round_trip": "#D63384", "posture": "#B01E2D", "collision": "#F06E5A", "torque": "#E69F00",
            "singular": "#7C4DFF"}
REPORTED = {"joint_limit": (Code.JOINT_LIMIT,), "round_trip": (Code.FK_MISMATCH, Code.FK_FAIL), "posture": (),
            "collision": (Code.COLLISION, Code.SELF_COLLISION, Code.ENVIRONMENT_COLLISION), "torque": (Code.TORQUE_LIMIT,),
            "singular": (Code.SINGULAR,)}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def hidden(traces, out):
    plt = _plt()
    fig, axes = plt.subplots(1, len(traces), figsize=(3.3 * len(traces), 2.8), dpi=120)
    nums = {}
    for ax, (name, tr) in zip(axes, traces.items()):
        ok = tr.solver_code == Code.OK
        final = tr.final_codes()
        rules = [r for r in RULES if r in REPORTED and np.any(ok & ((tr.failed & BIT[r]) > 0))]
        fails = [int(np.sum(ok & ((tr.failed & BIT[r]) > 0))) for r in rules]
        reported = [int(np.sum(ok & np.isin(final, [int(c) for c in REPORTED[r]]))) for r in rules]
        y = np.arange(len(rules))
        ax.barh(y + 0.2, fails, 0.4, color=[RULE_RGB[r] for r in rules], alpha=0.35, label="fails the rule (all checked)")
        ax.barh(y - 0.2, reported, 0.4, color=[RULE_RGB[r] for r in rules], label="reported in the map (first fail)")
        ax.set_yticks(y, [RULE_LABELS[r] for r in rules])
        ax.invert_yaxis()
        ax.set_title(LABELS[name], loc="left")
        ax.set_xlabel("IK answers")
        for i, (f, r) in enumerate(zip(fails, reported)):
            if f > r:
                ax.text(f, i + 0.2, f"  {f - r:,} hidden", va="center", fontsize=7, color="#444")
        nums[name] = {r: {"fails": f, "reported": rp, "hidden": f - rp} for r, f, rp in zip(rules, fails, reported)}
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[:2] if len(h) >= 2 else h, ["fails the rule (all checked)", "reported in the map (first fail)"], loc="lower center", ncol=2, fontsize=7, frameon=False)
    fig.suptitle("First fail wins: the saved map names one reason per answer; the others are never recorded", x=0.01, ha="left",
                 fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    fig.savefig(out / "audit-hidden-reasons.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return nums


def flips(traces, out):
    plt = _plt()
    sweeps = {
        "joint limits wider by (°)": ("limit_slack", np.arange(0, 31, 2.0), np.deg2rad),
        "obstacles thinner by (cm)": ("clearance_slack", np.arange(0, 10.5, 0.5), lambda v: v / 100),
        "singular threshold × (lower = laxer)": ("singular_scale", np.array([2.0, 1.5, 1.0, 0.75, 0.5, 0.25, 0.1]), lambda v: 1 / v),
        "torque limits ×": ("torque_scale", np.arange(1.0, 2.05, 0.1), lambda v: v),
    }
    fig, axes = plt.subplots(1, len(sweeps), figsize=(3.2 * len(sweeps), 2.7), dpi=120)
    nums = {}
    colors = {"ur5e_cell": "#0072B2", "shoulder3": "#CC79A7", "five_bar": "#009E73"}
    for ax, (title, (kw, values, conv)) in zip(axes, sweeps.items()):
        for name, tr in traces.items():
            if kw == "clearance_slack" and not np.isfinite(tr.clearance).any():
                continue
            if kw == "singular_scale" and not np.isfinite(tr.manip_ratio).any():
                continue
            if kw == "torque_scale" and not np.isfinite(tr.torque_ratio).any():
                continue
            base = int(tr.admitted().sum())
            gained = [int(tr.admitted(**{kw: conv(v)}).sum()) - base for v in values]
            ax.plot(values, gained, "o-", ms=2.5, color=colors[name], label=LABELS[name])
            nums.setdefault(name, {})[kw] = {f"{v:g}": g for v, g in zip(values, gained)}
        ax.set_xlabel(title)
        ax.set_ylabel("points gained vs today")
        ax.axhline(0, color="#ccc", lw=0.6)
        if kw == "singular_scale":
            ax.invert_xaxis()
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.suptitle("What if: relax one rule's threshold, re-decide every stored answer (no IK re-run)", x=0.01, ha="left", fontsize=9,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "audit-flips.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return nums


def near_miss(traces, out):
    """Answers rejected by exactly one rule: their violation. Joint limit in degrees past the limit (by joint),
    clearance in cm inside, torque as ratio over the limit."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.7), dpi=120)
    nums = {}
    for name, tr in traces.items():
        ok = tr.solver_code == Code.OK
        f = tr.failed & ~np.uint8(BIT["duplicate"])
        only = lambda r: ok & (f == BIT[r])  # noqa: E731
        jl = only("joint_limit")
        if jl.any():
            deg = np.rad2deg(-tr.limit_margin[jl])
            axes[0].hist(np.clip(deg, 0, 180), bins=60, histtype="step", lw=1.3, color=ARM_RGB[name], label=LABELS[name])
            nums.setdefault(name, {})["joint_limit_only"] = {"answers": int(jl.sum()), "within_5deg": int((deg <= 5).sum()),
                                                            "by_joint": {tr.meta["joint_names"][j]: int(n) for j, n in zip(*np.unique(tr.limit_joint[jl], return_counts=True))}}
        co = only("collision") & np.isfinite(tr.clearance)
        if co.any():
            cm = -100 * tr.clearance[co]
            axes[1].hist(np.clip(cm, 0, 30), bins=30, histtype="step", lw=1.3, color=ARM_RGB[name], label=LABELS[name])
            nums.setdefault(name, {})["collision_only"] = {"answers": int(co.sum()), "within_2cm": int((cm <= 2).sum())}
        to = only("torque")
        if to.any():
            axes[2].hist(np.clip(tr.torque_ratio[to], 1, 3), bins=40, histtype="step", lw=1.3, color=ARM_RGB[name], label=LABELS[name])
            nums.setdefault(name, {})["torque_only"] = {"answers": int(to.sum()), "within_10pct": int((tr.torque_ratio[to] <= 1.1).sum())}
    for ax, t in zip(axes, ("degrees past the joint limit (clipped at 180)", "cm inside an obstacle / under the floor", "torque / limit")):
        ax.set_xlabel(t)
        ax.set_ylabel("answers rejected by this rule alone")
        ax.set_yscale("log")
        ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("Near misses: answers ONE rule rejects, and by how much", x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "audit-near-miss.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return nums


def five_bar_solver_hidden():
    """The stock five-bar IK computes 4 motor-angle answers per target and returns NO_SOLUTION for those whose tool sits
    on the wrong side of the elbow line (robots/planar.py, "WHY not OK when the tool sits on the other side"). That is a
    policy too, but inside the solver, so no trace can see it. Count it by repeating the solver's geometry."""
    m = load("five_bar").reach
    spacing, proximal, distal = 0.12, 0.20, 0.24
    p = np.stack([m.positions[:, 0], m.positions[:, 2]], -1)
    reach_both = np.ones(len(p), bool)
    for mx in (-spacing / 2, spacing / 2):
        r = np.linalg.norm(p - [mx, 0.0], axis=1)
        c = (proximal ** 2 + r ** 2 - distal ** 2) / (2 * proximal * np.where(r > 1e-12, r, 1.0))
        reach_both &= np.abs(c) <= 1
    computed = reach_both.sum() * 4
    returned = int(np.sum(m.code[reach_both] != Code.NO_SOLUTION))
    return {"targets_geometrically_reachable": int(reach_both.sum()), "answers_computed": int(computed), "answers_returned_with_q": returned,
            "hidden_as_no_solution": int(computed - returned)}


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    traces = {n: PolicyTrace.load(OUT / n / "policy.trace.npz") for n in NAMES}
    nums = {"hidden": hidden(traces, out), "flips": flips(traces, out), "near_miss": near_miss(traces, out),
            "five_bar_solver_hidden": five_bar_solver_hidden()}
    (out / "audit-numbers.json").write_text(json.dumps(nums, indent=2))
    print(json.dumps(nums["five_bar_solver_hidden"]), json.dumps(nums["near_miss"])[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
