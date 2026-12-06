"""Build reports/invalid-points-proposals-2026-12-06.html: five ways to give invalid points (the failures, the holes, the
policy's rejections) first-class support, each with a working prototype's real output. Self-contained page: images are
inlined (JPEG for screenshots, palette PNG for charts) under ~1.1 MB.

    # 1. reach maps + policy traces (~4 min, the UR5e cell is most of it)
    taskset -c 2-5,16,17 uv run --project /home/bam/robot_reach --extra viz --with scipy python docs/proposals/invalid_points/compute.py
    # 2. static figures
    uv run --project /home/bam/robot_reach --extra viz --with scipy python docs/proposals/invalid_points/p5_failure_plots.py figures out/invalid_points/media
    uv run --project /home/bam/robot_reach --extra viz --with scipy python docs/proposals/invalid_points/audit_figures.py out/invalid_points/media
    # 3. viewer screenshots from the real running servers (headless Chrome)
    uv run --project /home/bam/robot_reach --extra viz --with scipy --with playwright==1.55.0 \
        python docs/proposals/invalid_points/record.py out/invalid_points/media
    # 4. this page
    uv run --project /home/bam/robot_reach --extra viz python docs/proposals/invalid_points/build_report.py

Every number is read from out/invalid_points/numbers.json and media/*.json (written by the prototypes); only the
criteria weights and scores are typed here, and they are judgement and say so.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTD = ROOT / "out" / "invalid_points"
MEDIA = OUTD / "media"
PAGE = ROOT / "reports" / "invalid-points-proposals-2026-12-06.html"

N = json.loads((OUTD / "numbers.json").read_text())
A = json.loads((MEDIA / "audit-numbers.json").read_text())
P5N = json.loads((MEDIA / "p5-numbers.json").read_text())
REC = json.loads((MEDIA / "record-log.json").read_text())
LABEL = {"ur5e_cell": "UR5e in a toy cell", "shoulder3": "3-DOF shoulder", "five_bar": "2-DOF five-bar"}
UR, SH, FB = N["ur5e_cell"], N["shoulder3"], N["five_bar"]
GH = "https://github.com/zacharyyamaoka/robot_reach/blob/main/"


def img(name: str, alt: str, width: int = 900, photo: bool = True) -> str:
    im = Image.open(MEDIA / name)
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    if photo:
        # WHY q58 at 900 px: 12 screenshots + 6 charts must fit the ~1.1 MB desktop-preview budget
        im.convert("RGB").save(buf, "JPEG", quality=58, optimize=True)
        mime = "image/jpeg"
    else:
        im.convert("RGB").quantize(colors=64, method=Image.Quantize.MEDIANCUT).save(buf, "PNG", optimize=True)
        mime = "image/png"
    data = base64.b64encode(buf.getvalue()).decode()
    return f'<figure><img src="data:{mime};base64,{data}" alt="{html.escape(alt)}"><figcaption>{alt}</figcaption></figure>'


def code(text: str) -> str:
    return f"<pre><code>{html.escape(text.strip())}</code></pre>"


def src(path: str, line: int | str) -> str:
    return f'<a href="{GH}{path}#L{str(line).split("-")[0]}"><code>{path.split("/")[-1]}:{line}</code></a>'


def n(v) -> str:
    return f"{v:,}"


# ---------------------------------------------------------------------------------------------- criteria
CRITERIA = [  # (name, weight %, meaning) - weights are judgement
    ("Finds holes at a glance", 20, "Open the viewer: are the unreachable gaps INSIDE the workspace obvious in under 10 s?"),
    ("Explains a single failure", 20, "Click one bad point: which rule, which joint / link, by how much?"),
    ("Audits the policy", 20, "Solver found q, policy said no: per rule, how often, how close, what if it were relaxed?"),
    ("Cost", 15, "Build + maintain effort and runtime per interaction."),
    ("Storage", 10, "Extra bytes on disk; pickle-free npz/json either way."),
    ("Fits the existing viewer", 15, "Reuses the reach viewer's panel, legend, selection and overlay seam instead of a parallel UI."),
]
SCORES = {  # 1-5 per criterion, same order - judgement from building the prototypes
    "1 · Failure layer (voxels by reason)": (3, 2, 2, 5, 5, 5),
    "2 · Holes (enclosed voids, flood fill)": (5, 2, 1, 4, 5, 4),
    "3 · Why-not panel (live re-solve, ghost arm)": (1, 5, 4, 4, 5, 5),
    "4 · Policy audit (rules off, what-if sliders)": (3, 3, 5, 2, 2, 3),
    "5 · Failure plots (layer atlas, profiles)": (4, 1, 2, 5, 5, 3),
}


def weighted(sc) -> float:
    return sum(s * w for s, (_, w, _) in zip(sc, CRITERIA)) / 100


def criteria_table() -> str:
    head = "".join(f"<th>{html.escape(c)}<br><small>{w} %</small></th>" for c, w, _ in CRITERIA)
    rows = []
    for name, sc in sorted(SCORES.items(), key=lambda kv: -weighted(kv[1])):
        cells = "".join(f'<td class="s{s}">{s}</td>' for s in sc)
        rows.append(f"<tr><th>{html.escape(name)}</th>{cells}<td><b>{weighted(sc):.2f}</b></td></tr>")
    meaning = "".join(f"<li><b>{html.escape(c)} ({w} %)</b>: {html.escape(m)}</li>" for c, w, m in CRITERIA)
    return (f"<ul class=crit>{meaning}</ul><div class=scroll><table class=score><tr><th>Proposal</th>{head}<th>Weighted /5</th></tr>"
            f"{''.join(rows)}</table></div><p class=note>Scores are my judgement after building each prototype. No single proposal "
            "covers all three jobs (holes, one failure, the policy); the recommendation is the combination that does at the lowest "
            "storage cost.</p>")


# ---------------------------------------------------------------------------------------------- measurement
def exists_table() -> str:
    rows = [
        ("Final code per (point, orientation, IK slot)", "yes", f"{src('src/robot_reach/reach.py', 69)} <code>code (P, O, S) int8</code>"),
        ("Joints of the WORKING answers", "yes", f"{src('src/robot_reach/reach.py', '339-341')} keeps <code>sol_q</code> for code == OK only"),
        ("Joints of the REJECTED answers", "<b>no</b>", f"dropped at {src('src/robot_reach/reach.py', 339)}: "
         f"{n(UR['rejected_answers_q_dropped'])} of {n(UR['answers'])} UR-cell answers ({100 * UR['rejected_answers_q_dropped'] / UR['answers']:.0f} %)"),
        ("Every rule an answer fails", "<b>no</b>", f"first fail wins: {src('src/robot_reach/reach.py', '282-336')}; a branch out of its limits is never FK'd, collided, torque- or singular-checked"),
        ("Which joint broke the limit, by how much", "<b>no</b>", f"{src('src/robot_reach/reach.py', 286)} reduces to one bool over all joints"),
        ("Collision clearance / torque ratio / manipulability", "<b>no</b>", "only the code; the adapter's distance and the ratios are thrown away"),
        ("What the solver itself filtered", "<b>no</b>", f"the five-bar IK returns NO_SOLUTION for wrong-assembly answers it computed ({src('src/robot_reach/robots/planar.py', 228)}): "
         f"{n(A['five_bar_solver_hidden']['hidden_as_no_solution'])} of {n(A['five_bar_solver_hidden']['answers_computed'])}"),
        ("FK-cloud and joint-map codes", "yes", "<code>cloud_code</code>, <code>JointMap.code</code> (joint space, first fail wins too: "
         f"{src('src/robot_reach/arm.py', 289)})"),
        ("A viewer for the failures", "partial", f"empty voxels are tiny grey; clicking one says <i>“No valid solution here.”</i> ({src('src/robot_reach/viewer.py', 1289)}); "
         f"only the planar figure colours empty cells by reason ({src('src/robot_reach/plots.py', 246)})"),
    ]
    body = "".join(f"<tr><th>{a}</th><td>{b}</td><td>{c}</td></tr>" for a, b, c in rows)
    return f"<div class=scroll><table><tr><th>Failure data</th><th>Saved today?</th><th>Where / what is lost</th></tr>{body}</table></div>"


def arms_table() -> str:
    head = "".join(f"<th>{LABEL[k]}</th>" for k in LABEL)

    def row(name, f):
        return f"<tr><th>{name}</th>" + "".join(f"<td>{f(N[k])}</td>" for k in LABEL) + "</tr>"

    pct = lambda a, b: f"{100 * a / b:.0f} %" if b else "–"  # noqa: E731
    rows = [
        row("grid points × orientations × IK slots", lambda d: f"{n(d['positions'])} × {d['orientations']} × {d['slots']}"),
        row("IK answers with a q (solver said OK)", lambda d: n(d["answers_solver_ok"])),
        row("…kept in the saved map (working)", lambda d: n(d["ok_solutions_stored"])),
        row("…rejected by the policy, q dropped", lambda d: f"{n(d['rejected_answers_q_dropped'])} ({pct(d['rejected_answers_q_dropped'], d['answers_solver_ok'])})"),
        row("…failing 2+ rules (only the first is recorded)", lambda d: n(d["multi_rule_answers"])),
        row("points the solver reaches", lambda d: n(d["points"]["solver_reached"])),
        row("…the policy admits (= reachable)", lambda d: n(d["points"]["admitted"])),
        row("…rejected by the policy", lambda d: f"<b>{n(d['points']['rejected_by_policy'])}</b>"),
        row("…blocked by ONE rule alone", lambda d: ", ".join(f"{k.replace('_', ' ')} {n(v)}" for k, v in d["blocked_points_by_rule"].items())),
        row("holes in reachable: 3-D voids / per-layer", lambda d: f"{d['holes']['voids']} ({d['holes']['void_points']} pts) / {d['holes']['slice_holes']} ({d['holes']['slice_hole_points']} pts)"),
        row("trace rebuilds the saved codes", lambda d: f"{100 * d['replay_agree']:.4f} % ({d['replay_mismatch_slots']} slots differ)"),
        row("reach.reach.npz / full trace / slim trace", lambda d: f"{d['bytes']['reach.reach.npz'] / 1e6:.2f} / {d['bytes']['policy.trace.npz'] / 1e6:.2f} / {d['bytes']['policy.slim.npz'] / 1e6:.2f} MB"),
    ]
    return f"<div class=scroll><table><tr><th></th>{head}</tr>{''.join(rows)}</table></div>"


# ---------------------------------------------------------------------------------------------- proposals
def proposal(num, title, lede, media, proved, pros, cons, effort, storage, api, run):
    return f"""
<section class=prop id=p{num}>
<h2><span class=num>{num}</span> {html.escape(title)}</h2>
<p class=lede>{lede}</p>
{media}
<h3>What the prototype showed</h3>{proved}
<div class=pc><div><h3>For</h3><ul>{''.join(f'<li>{p}</li>' for p in pros)}</ul></div>
<div><h3>Against</h3><ul>{''.join(f'<li>{c}</li>' for c in cons)}</ul></div></div>
<p><b>Effort to land:</b> {effort} · <b>Storage:</b> {storage}</p>
<h3>API / viewer sketch</h3>{code(api)}
<p class=run>Prototype: <code>{html.escape(run)}</code></p>
</section>"""


def build() -> str:
    lv = UR["holes"]["by_level"]
    fl, nm, hid = A["flips"], A["near_miss"], A["hidden"]
    p1 = proposal(
        1, "Failure layer: every failing point, coloured by why",
        "A <b>Failures</b> folder in the reach viewer swaps the workspace voxels for the points that do NOT work, each coloured by "
        "its reason (the one closest to working, or the most common), with a legend row per reason that hides it. "
        "<b>Failing points → partial</b> adds the reachable points that lose orientations, coloured by why those orientations fail. "
        "The working map stays as a faint green ghost.",
        img("p1-02-ur-policy-only.png", "UR5e cell, unreachable points with “no IK solution” unticked: what is left is the POLICY's doing. "
            "Floor layer salmon (environment), joint-limit ring blue, base keep-out dark red, the camera box upper right, one singular point.")
        + img("p1-03-ur-partial.png", "Failing points → partial: reachable points that lose orientations. The UR's wrist-singular column "
              "over the base (purple) and the joint-limit shell show up; neither is visible in the stock “workspace” colouring.")
        + img("p1-05-five-bar.png", "Five-bar (planar): joint limits (blue) cut two lobes, singular bands (purple) circle the motors, torque (amber) at the shoulders."),
        "<ul><li>Reads only <code>ReachMap.code</code>: zero analysis, zero storage. Redraw is one <code>np.any</code> per reason.</li>"
        "<li>Finding: three policy reasons are near-white in <code>CODE_COLORS</code> on purpose (JOINT_LIMIT 230, FK_FAIL 205, NO_SOLUTION 242: "
        "“white means empty”). On a layer of failures they vanish, so the prototype uses a failure palette that keeps only NO_SOLUTION grey.</li>"
        f"<li>Finding: src has two different failure orders — {src('src/robot_reach/plots.py', 246)} (closest to working) and "
        f"{src('src/robot_reach/joint_space.py', 36)} (<code>FAILURE_PRECEDENCE</code>). A failure layer needs one.</li></ul>",
        ["Answers “where are the failures and why” in one look, from data every saved result already has.",
         "Same seam as the stock overlay (batched cubes, click → stock selection); the legend-row pattern already exists.",
         "Unticking “no IK solution” leaves exactly the policy's footprint — a cheap first audit."],
        ["One reason per point: first fail wins, so a point blocked by limits AND collision reads as limits only "
         f"(UR cell: {n(hid['ur5e_cell']['collision']['hidden'])} collision verdicts never recorded).",
         "Interior holes are hidden behind the outer shell unless you cut (the stock Cut works) — see proposal 2.",
         "Needs a decision on the palette (below)."],
        "~½ day: a <code>Colour by → failure reason</code> entry + a Show “failing” filter in <code>overlay.bins</code>; the legend list already handles hide/count.",
        "none",
        """
overlay.color_by = "failure reason"            # bins(): one row per Code present, closest-to-working first
overlay.kind = "failing"                       # or "partial": reachable points that lose orientations
overlay.update(hidden={"NO_SOLUTION"})         # the policy's footprint only
reach.failure_reason(rule="closest")           # (P,) Code — ONE shared precedence (codes.FAILURE_ORDER)""",
        "uv run --project /home/bam/robot_reach --extra viz python docs/proposals/invalid_points/p1_failure_layer.py ur5e_cell")

    p2 = proposal(
        2, "Holes: unreachable points the workspace encloses",
        "Flood fill from outside the grid through unreachable cells (<code>scipy.ndimage.label</code>, 6-connected); every unreachable "
        "cell NOT reached is a hole. Two kinds, because they answer different questions: <b>3-D voids</b> (floating gaps — an obstacle "
        "in mid-air) and <b>holes per layer</b> (enclosed within its own z layer — what bites a belt or a table). Per workspace level, "
        "numbered, coloured magenta or by reason, inside a see-through shell.",
        img("p2-01-ur-topdown-voids.png", f"UR5e cell, top-down workspace, 3-D voids coloured by reason: {lv['four_dof']['voids']} voids, "
            f"{lv['four_dof']['void_points']} points — the camera box (9 points, environment collision) and two one-point voids below it "
            "(a collision and a singular one). The panel lists each with centre and reason.")
        + img("p2-02-ur-hemisphere-layers.png", f"Hemisphere workspace, holes per layer: {lv['hemisphere']['slice_holes']} holes, "
              f"{lv['hemisphere']['slice_hole_points']} points — the column over the base (no hemisphere of approaches straight above "
              "the shoulder) plus the camera box. A 3-D flood fill misses the column entirely: it opens to the outside at the top."),
        f"<ul><li>Holes found (reachable / top-down / hemisphere / dexterous) on the UR cell: 3-D voids "
        f"{lv['reachable']['voids']} / {lv['four_dof']['voids']} / {lv['hemisphere']['voids']} / {lv['dexterous']['voids']}; per-layer holes "
        f"{lv['reachable']['slice_holes']} / {lv['four_dof']['slice_holes']} / {lv['hemisphere']['slice_holes']} / {lv['dexterous']['slice_holes']}. "
        f"Shoulder: {SH['holes']['slice_holes']} per-layer holes ({SH['holes']['slice_hole_points']} pts, the base column). "
        "Five-bar: none — its no-go pocket at the motors connects to the outside through the joint-limit lobes, so it is a bay, not a hole.</li>"
        "<li>Both definitions were needed: the 3-D one alone would have reported the UR's reachable map as having one 4-point hole and "
        "missed the base column.</li></ul>",
        ["The only proposal that answers “holes” directly, and it ranks them (size, centre, reason).",
         "~40 lines over the saved masks; works per level and per IK-configuration filter.",
         "The per-layer kind matches how a cell is used (a belt is a layer)."],
        ["A hole is defined by the grid: at 0.1 m the camera box is 4–9 voxels; a 2 cm post would be invisible. Holes ≤ the voxel are not found.",
         "Needs scipy (or a ~30-line BFS in numpy to keep the core numpy-only).",
         "Says nothing about WHY beyond the reason colour; pairs with proposal 3 on click."],
        "~½ day: <code>holes.py</code> in the package (numpy BFS) + a <b>Holes</b> Show option in the overlay.",
        "none (computed on the fly in ~10 ms)",
        """
from robot_reach.holes import find_holes
h = find_holes(reach.positions, step, reach.workspace("hemisphere"))
h.void, h.slice_hole            # (P,) bool; h.void_label / h.slice_label number them
overlay.kind = "holes:hemisphere/per-layer"    # a Show entry; legend rows = the holes, largest first""",
        "uv run --project /home/bam/robot_reach --extra viz --with scipy python docs/proposals/invalid_points/p2_holes.py ur5e_cell --level hemisphere --kind \"holes per layer\"")

    p3 = proposal(
        3, "Why-not panel: click any point, see every rejected answer",
        "Click a voxel — an empty one too. The panel re-solves IK at that one point (132 targets) with the same checks "
        "<code>reach_map</code> runs, but every rule on every answer, and shows (a) one picture of all orientation × IK-slot codes, "
        "(b) the rejected answers closest to working, one at a time on a slider, drawn as a <b>red ghost arm</b> with the joint past its "
        "limit marked blue and contact points red, and (c) each failing rule in words with its margin.",
        img("p3-01-ur-joint-limit.png", "A point the joint limits alone block (x −0.96 m, table height). Answer 1 of 48: shoulder_lift (J2) "
            "at +4.3°, 4.3° past its 0° limit — the cell's “upper arm above horizontal” rule. Re-solved live in 5 ms; matches the saved map.")
        + img("p3-02-ur-camera-box.png", "Inside the camera box: 1,056 rejected answers. The picture shows salmon everywhere (environment "
              "collision) with blue where limits fail first; the panel says the ghost's wrist is 6.6 cm inside the box.")
        + img("p3-04-shoulder3-torque.png", "3-DOF shoulder, a point torque alone blocks: the elbow needs 0.4 % more than its 1.5 N·m "
              "limit. A rejection by a hair — exactly the “is the policy right?” question, answered on one click."),
        "<ul><li>Zero storage: the clicked point is re-solved in 1–55 ms (UR: 132 targets × 8 slots) — no trace on disk needed.</li>"
        "<li>The live codes are compared with the saved map's codes for that point on every click; all recorded clicks (4 points, 3 arms) "
        "matched.</li>"
        "<li>It reports EVERY rule, not first fail: the camera-box point fails collision on all 1,056 rejected answers although the map "
        "names joint limits for 240 of them.</li></ul>",
        ["Explains one failure completely: rule, joint or link, margin, posture — what “No valid solution here.” cannot.",
         "No storage, no schema bump: it needs only the live arm (rebuilt from <code>meta[\"factory\"]</code> — the UR cell's factory "
         "is a file path for that reason).",
         "Fits the stock Selected-point panel: the ghost is the stock arm drawing in red."],
        ["Needs the live arm: a result whose factory can't be rebuilt shows codes only.",
         "One point at a time: no overview (that is proposals 1, 2, 5).",
         "Margins depend on the adapter: the toy cell returns a clearance; a bool-only collision checker gives the reason without “how much”."],
        "~1 day: <code>reach.explain(arm, p)</code> (the per-rule checks, factored out of <code>reach_map</code> so they cannot drift) + the panel.",
        "none",
        """
why = reach.explain(result, p)                  # live: re-solves the point; every rule on every answer
why.codes                                       # (O, S) the saved codes, re-derived (checked against the map)
for answer in why.rejected(order="closest"):    # fewest failing rules, smallest violation first
    answer.q, answer.failed                     # joints; {"joint_limit": JointLimit(joint=1, past_deg=4.3), "collision": Clearance(-0.066)}
viewer.ghost(answer)                            # red skeleton, violated joint / contacts marked""",
        "uv run --project /home/bam/robot_reach --extra viz python docs/proposals/invalid_points/p3_why_panel.py ur5e_cell --select 0.3438,0.3125,0.5438")

    ur_flip, sh_flip, fb_flip = fl["ur5e_cell"], fl["shoulder3"], fl["five_bar"]
    p4 = proposal(
        4, "Policy audit: solver said yes, policy said no — per rule, with what-ifs",
        "Store a <b>policy trace</b> beside the map: for every answer the solver returned, a bit per rule (all rules evaluated, no short "
        "circuit) and one margin per rule. The audit mode draws the points the solver reaches but the policy rejects, coloured by the rule "
        "that ALONE blocks them; tick a rule off or slide a threshold (joint limits wider, obstacles thinner, singular / torque scaled) and "
        "every stored answer is re-decided — no IK re-run — with flips drawn loud.",
        img("p4-03-ur-thinner-3cm.png", f"UR5e cell, obstacles 3 cm thinner: +{ur_flip['clearance_slack']['3']} points (green, round the camera "
            f"box and base). {n(UR['points']['rejected_by_policy'])} points are solver-reached but rejected; collision alone blocks "
            f"{n(UR['blocked_points_by_rule'].get('collision', 0))}. Re-deciding 2.27 M answers took 17–36 ms.")
        + img("p4-04-shoulder3-torque-1.2.png", f"3-DOF shoulder, torque limits × 1.2: +{sh_flip['torque_scale']['1.2']} points "
              f"(+{100 * sh_flip['torque_scale']['1.2'] / SH['points']['admitted']:.0f} %). Its torque rule is the policy's biggest single blocker.")
        + img("audit-flips.png", "The what-if curves (static twin of the sliders): points gained per relaxed threshold. The UR cliff at "
              "6.5 cm is the layer of grid points just under the table: one slider over floor + obstacles is wrong; it needs one per obstacle.", photo=False)
        + img("audit-near-miss.png", "Near misses: answers ONE rule rejects, and by how much (log scale).", photo=False),
        f"<ul><li>Oracle: the trace rebuilds the library's own codes exactly on all three arms (100 %, 0 slots differ) — the audit audits the "
        "real policy, not a re-implementation of it.</li>"
        f"<li>Shoulder: {n(nm['shoulder3']['torque_only']['within_10pct'])} of {n(nm['shoulder3']['torque_only']['answers'])} torque-only "
        f"rejections are within 10 % of the limit; torque × 1.1 alone admits +{sh_flip['torque_scale']['1.1']} points. "
        f"UR: {n(nm['ur5e_cell']['joint_limit_only']['within_5deg'])} of {n(nm['ur5e_cell']['joint_limit_only']['answers'])} joint-limit-only "
        f"rejections are within 5°; shoulder_lift causes {n(nm['ur5e_cell']['joint_limit_only']['by_joint']['shoulder_lift'])} of them.</li>"
        f"<li>Five-bar: limits + 10° → +{fb_flip['limit_slack']['10']} points; its singular rule does not move under any threshold because "
        "it is the mechanism's own bool (<code>Arm.singular</code>). An admit rule that returns a margin can be audited; a bool cannot.</li></ul>",
        ["The only proposal that answers “is the policy correct?”: which rule costs how much workspace, and how close the rejections are.",
         "Instant what-ifs from stored margins; the same arrays make the static curves for a report.",
         "Generalises to a private admit table (the bam_fb_v2 five-bar's): each admit rule is one more bit + margin."],
        [f"Storage: full trace {UR['bytes']['policy.trace.npz'] / 1e6:.1f} MB for the UR cell ({UR['bytes']['policy.trace.npz'] / UR['bytes']['reach.reach.npz']:.1f}× its map); "
         f"slim (bits + float16 margins, no q) {UR['bytes']['policy.slim.npz'] / 1e6:.1f} MB ({UR['bytes']['policy.slim.npz'] / UR['bytes']['reach.reach.npz']:.1f}×).",
         f"Compute: {UR['seconds']['trace']:.0f} s vs {UR['seconds']['analyze']:.0f} s for analyze, because collision and manipulability run on "
         "every answer instead of the survivors. Folded into reach_map it would cost about the difference, opt-in.",
         "Thresholds are only slidable where the rule returns a margin (limits, clearance, torque, manipulability)."],
        "~2 days: <code>reach_map(trace=\"slim\")</code> keeping bits + margins (schema <code>robot_reach.policy_trace.v1</code>), "
        "<code>PolicyTrace.replay/what_if/blocking_rule</code>, the audit folder.",
        f"opt-in: +{UR['bytes']['policy.slim.npz'] / 1e6:.1f} MB slim / +{UR['bytes']['policy.trace.npz'] / 1e6:.1f} MB full (UR cell, 0.1 m)",
        """
result = reach.analyze(arm, trace="slim")      # policy.slim.npz beside reach.reach.npz; pickle-free
audit = result.policy                          # PolicyTrace
audit.blocking_rule()                          # (P,) the rule that alone blocks each rejected point
audit.admitted(enabled={"torque": False})      # what if this rule did not exist
audit.admitted(limit_slack=np.deg2rad(10), clearance_slack=0.02, torque_scale=1.1)
arm.admit_rules = {"fold_margin": lambda q: margin_m}   # an arm's own admit table: a margin per rule, not a bool""",
        "uv run --project /home/bam/robot_reach --extra viz python docs/proposals/invalid_points/p4_policy_audit.py shoulder3 --torque 1.2")

    p5 = proposal(
        5, "Failure plots: layers and profiles, matplotlib",
        "2-D pictures of where and why, from the saved map alone: a <b>layer atlas</b> (horizontal slices; planar arms: their plane) with "
        "every cell coloured by why nothing works there and per-layer holes ringed, and a <b>profile</b> — the share of IK answers ending "
        "on each code against distance from the base axis and against height. In a report, a notebook, or the viewer's side panel.",
        img("p5-atlas-ur5e_cell.png", f"UR5e cell, {P5N['ur5e_cell']['atlas']['layers']} layers: table layer salmon, joint-limit ring, the base "
            "column ringed at z +0.04 and +0.24, the camera box ringed at z +0.54.", photo=False)
        + img("p5-profile-shoulder3.png", "3-DOF shoulder: what every IK answer ended as, by distance and by height — torque grows with reach, "
              "the floor owns everything below z = 0.", photo=False)
        + img("p5-01-ur-panel.png", "The same atlas inside the viewer's side panel: it fits, but at panel width it is a thumbnail."),
        "<ul><li>Pure functions of <code>ReachMap</code> (+ proposal 2's holes); the same pattern as <code>plots.plane_figure</code>.</li>"
        "<li>The profile shows trends the 3-D view hides (torque share vs reach) but cannot locate a single point.</li></ul>",
        ["Cheapest, shareable, diffable in a PR; good for reports and for comparing policies side by side.",
         "Planar arms get their true picture (the five-bar's plane) for free."],
        ["Static: no click, no ghost, no what-if.", "In the side panel it is too small to read; it wants its own pane or a saved PNG.",
         "Layer choice hides what is between layers."],
        "~½ day: <code>plots.failure_atlas(result)</code>, <code>plots.failure_profile(result)</code>, both in <code>save_figures</code>.",
        "none",
        """
from robot_reach.plots import failure_atlas, failure_profile
failure_atlas(result, layers=8).savefig("atlas.png")     # cells by closest-to-working reason, holes ringed
failure_profile(result).savefig("profile.png")           # share of answers by code vs radius / height""",
        "uv run --project /home/bam/robot_reach --extra viz --with scipy python docs/proposals/invalid_points/p5_failure_plots.py view ur5e_cell")

    errors = sum(len(v["errors"]) for v in REC["shots"].values())
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Invalid Points Proposals</title><style>{CSS}</style></head><body><main>
<p class=kicker>robot_reach · proposals · 2026-12-06</p>
<h1>Invalid points: five ways to show where the arm fails, and why</h1>
<p class=verdict><b>Recommend 3 + 1 (+ 2 as a Show option) now, 4 opt-in later.</b> The why-not panel and a failure layer need no new
storage and answer “where are the failures” and “why this one”; holes are a 40-line Show entry on the same layer. The policy audit is
the only way to answer “is the policy right”, but it needs a trace on disk (UR cell: +{UR['bytes']['policy.slim.npz'] / 1e6:.1f} MB slim) —
worth it once there is a policy to audit (the private five-bar admit table). On branch <code>proposals/invalid-points</code>; nothing in
<code>src/</code> changed.</p>

<nav><a href=#measure>Measured first</a> · <a href=#criteria>Criteria</a> · <a href=#prior>Prior art</a> · <a href=#p1>1 Failure layer</a> ·
<a href=#p2>2 Holes</a> · <a href=#p3>3 Why-not panel</a> · <a href=#p4>4 Policy audit</a> · <a href=#p5>5 Plots</a> · <a href=#rec>Recommendation</a> · <a href=#handoff>Decided / left</a></nav>

<section id=measure><h2>Measured first: what a saved result knows about failures</h2>
<p>Three public arms, each with a real policy: the stock UR5e in a toy cell (limits tightened — shoulder_lift ≤ 0°, elbow ±150°, pan ±170° —
table at z = 0 via <code>analyze(floor_z=0)</code>, and a toy collision adapter: a camera box and a wrist keep-out column round the base),
the 3-DOF shoulder on a floor (torque limits), and the 2-DOF five-bar (limits, transmission singularity, torque). For each, a
<b>policy trace</b> (<code>policy_trace.py</code>) re-solved IK at every target and evaluated every rule on every answer, keeping a margin
per rule — and its replay must reproduce the saved map's codes exactly. It does: <b>100 %</b>, 0 slots off, on all three.</p>
{exists_table()}
{arms_table()}
{img("audit-hidden-reasons.png", "First fail wins: per rule, answers that fail it vs answers the map reports it for. On the UR cell, "
     f"{n(hid['ur5e_cell']['collision']['hidden'])} collision verdicts are hidden behind the joint limit check.", photo=False)}
<p><b>So:</b> “where are the failures” and “holes” can be answered from today's data (the codes). “Which rule, which joint, how much” and
“what if this rule were relaxed” cannot: the rejected q, every rule after the first, and every margin are gone. They can be had live for
one point (proposal 3, no storage) or for the whole map with a trace (proposal 4, opt-in storage).</p></section>

<section id=criteria><h2>Criteria, weighted, then the scores</h2>{criteria_table()}</section>

<section id=prior><h2>Prior art</h2><ul>
<li><b>Capability / reachability maps</b> (Zacharias et al., IROS 2007; <a href="https://github.com/ros-industrial-consortium/reuleaux">Reuleaux</a>):
voxels coloured by a reachability index — the success side only. robot_reach's levels are this.</li>
<li><b>ROS-Industrial <a href="https://github.com/ros-industrial/reach">REACH</a></b>: a study runs IK per target and colours each target by
score, unreachable ones included — failures as points, but one score, no reason per rule.</li>
<li><b>MoveIt RViz motion-planning plugin</b>: an invalid goal state is drawn red with the colliding links highlighted — the ghost arm of
proposal 3, for one state.</li>
<li><b>Flood-fill void detection</b> (connected components of the empty cells of an occupancy grid, the idea behind
<code>scipy.ndimage.binary_fill_holes</code>): proposal 2.</li>
<li><b>Constraint sensitivity / what-if</b> (slack variables in optimisation-based IK, e.g. Drake's infeasible-constraint reporting): the
idea behind proposal 4's sliders — keep the margin, not just pass/fail.</li></ul>
<p class=note>What none of them does, and robot_reach can: one code vocabulary for every reason, every IK answer kept, and a replay that is
proven identical to the library's own decision.</p></section>

{p1}{p2}{p3}{p4}{p5}

<section id=rec><h2>Recommendation</h2>
<ol><li><b>Now — proposal 3 + proposal 1, with proposal 2 as a Show option.</b> A <code>failure reason</code> colouring and a
<code>failing / partial / holes</code> Show filter on the existing overlay, and the why-not panel on click. No storage, no schema bump,
answers holes, where and why-this-one. Prerequisite: factor <code>reach_map</code>'s checks into one function both it and
<code>explain()</code> call, so they cannot drift (the prototype's replay check is the test).</li>
<li><b>Later, opt-in — proposal 4</b>, when there is a policy worth auditing (an arm's admit table). Store the slim trace
(bits + float16 margins); let admit rules return a margin, not a bool.</li>
<li><b>Proposal 5</b> as two figures in <code>plots.save_figures</code> for reports; not in the side panel.</li></ol></section>

<section id=handoff><h2>Decided for you, left, and needs you</h2>
<h3>Decided for you (each is one edit to undo)</h3><ul>
<li>A failure palette inside the failure views only (JOINT_LIMIT blue, FK_FAIL brown); <code>CODE_COLORS</code> untouched.</li>
<li>“Closest to working” as the default reason per point (plots.py's order), “most common” as the alternative.</li>
<li>Two hole definitions (3-D voids and per-layer), per-layer along z (planar arms: their plane).</li>
<li>The UR cell's factory is a file path (arms.py) so <code>rr.load</code> rebuilds the tightened arm, not the stock UR5e.</li></ul>
<h3>Left</h3><ul>
<li>Landing in src/ (another lane is editing viewer.py now): after it merges, proposals 1 + 3 are ~1.5 days.</li>
<li>No hero video: the page is capped at ~1.1 MB; the stills are from the real servers ({len(REC['shots'])} runs, {errors} page errors).</li>
<li>The private five-bar admit table was not visible here; proposal 4's admit-rule API is a sketch until it is tried on that arm.</li></ul>
<h3>Needs you</h3><ul>
<li><b>Palette:</b> keep “white means empty” for JOINT_LIMIT / FK_FAIL everywhere (one vocabulary), or let failure views saturate them?
Recommendation: saturate in failure views only (what the prototypes do).</li></ul></section>
</main></body></html>"""


CSS = """
:root{--ink:#1f2328;--muted:#59636e;--line:#d0d7de;--bg:#ffffff;--card:#f6f8fa;--accent:#0969da;--good:#1a7f37}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--ink:#e6edf3;--muted:#9198a1;--line:#3d444d;--bg:#0d1117;--card:#151b23;--accent:#4493f8;--good:#3fb950}}
:root[data-theme="dark"]{--ink:#e6edf3;--muted:#9198a1;--line:#3d444d;--bg:#0d1117;--card:#151b23;--accent:#4493f8;--good:#3fb950}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1040px;margin:0 auto;padding:24px 16px 80px}h1{font-size:28px;line-height:1.2;margin:4px 0 12px}
h2{font-size:21px;margin:40px 0 10px;border-top:1px solid var(--line);padding-top:24px}h3{font-size:15px;margin:18px 0 6px}
.kicker{color:var(--muted);font-size:13px;margin:0}.verdict{background:var(--card);border-left:4px solid var(--good);padding:12px 16px;border-radius:6px}
nav{font-size:13px;color:var(--muted);margin:16px 0}nav a{color:var(--accent);text-decoration:none}
a{color:var(--accent)}code{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace}pre{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px 12px;overflow-x:auto}
figure{margin:14px 0}figure img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:6px;background:#fff}
figcaption{font-size:13px;color:var(--muted);margin-top:4px}.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:13px;margin:10px 0;width:100%}th,td{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{background:var(--card);font-weight:600}.score td{text-align:center}.s5{background:rgba(26,127,55,.28)}.s4{background:rgba(26,127,55,.16)}
.s3{background:rgba(154,103,0,.12)}.s2{background:rgba(207,34,46,.12)}.s1{background:rgba(207,34,46,.24)}
.num{display:inline-block;width:30px;height:30px;line-height:30px;text-align:center;border-radius:50%;background:var(--accent);color:#fff;font-size:16px;margin-right:6px}
.lede{font-size:15.5px}.pc{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media (max-width:700px){.pc{grid-template-columns:1fr}}
.note{font-size:13px;color:var(--muted)}.run{font-size:12.5px;color:var(--muted);overflow-wrap:anywhere}.crit{font-size:13.5px}
"""


if __name__ == "__main__":
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(build())
    print(PAGE, f"{PAGE.stat().st_size / 1e6:.2f} MB")
