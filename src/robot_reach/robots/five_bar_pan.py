"""A five-bar arm that pans its plane (J1) and carries a Y-X-Y wrist (W1-W3) with a claw: task-space IK and FK.

The arm is bam_fb_v2 (BAM's full arm), but nothing here is hard-coded to it: every length, offset and axis is
data on `FiveBarPanArm`. Its source is bam_rack_twin's ``hardware/full_arm_pan.py`` (``solve``, ``fk``,
``rodrigues``, ``tilt_rotation``) and the five-bar maths it calls in bam_fivebar (``tool_ik``,
``inverse_pose``, ``fold_margins``) and five_bar (``rr_ik``, ``ik``, ``fk``), copied here with the same
floating-point operations in the same order, so the same inputs give the same floats, bit for bit
(tests/test_five_bar_pan_parity.py holds it to ~5000 calls recorded from a twin pick on 2026-12-04).

WHY here (2026-12-04, the mini PC's C++ switch): that IK is ~0.4 s of every pick's planning and is stable by
nature (the arm's chain does not churn), so it belongs in the stable reach package, behind the language line:
`FiveBarPanIK` is the Python reference, `robot_reach.robots.five_bar_pan_cpp.FiveBarPanIKCpp` its C++ twin
with the same outside (robot-sdk.toml ``[[implementations]]``). The planner's adapter (its ``PanPose``, its
belt global, its claw-yaw words) stays in bam_rack_twin: docs/five_bar_pan_hook.md.

Frames (the source's): the plane frame has its origin on C1's axis, x along the spine, y down, z across; "world"
is that frame at J1 = 0, "arm" the frame J1 turned (the five-bar's plane). J1 turns about the line
``j1_axis_yz`` parallel to x. Base axes are the arm's base_link; ``base_to_plane`` maps them to the plane's.
Radians and metres.

Branches (Zach, 2026-12-01: IK returns every branch, judged afterwards): ``solve`` takes the branch it is asked
for - the wrist family (+1: W2 in (0, pi), -1: W2 flipped), the RR elbow of L1/L2 (-1: the working branch, +1
its reflection) and the J1 shoulder root (+1: the five-bar below J1's axis, -1 the other root) - and returns
why it failed (``why`` "reach" or "assembly", ``miss`` in m) rather than only None. Limits and self-collision
are the caller's policy on top.

numpy's own rounding is part of "the same floats": a 3x3 product here is numpy's (each element a fused
multiply-add chain), and a vector norm is numpy's dot, whose rounding depends on the CPU's OpenBLAS kernel. The
C++ twin reproduces both (five_bar_pan_cpp's WHY); this module simply calls numpy, as the source does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TAU = 2.0 * math.pi
WRIST_FAMILIES = (1, -1)
ELBOWS = (-1, 1)
SHOULDERS = (1, -1)


@dataclass(frozen=True, eq=False)
class FiveBarPanArm:
    """The arm's geometry as data (m, rad). Defaults: bam_fb_v2 (cad-exporter 09374d7's URDF; bam_fivebar's
    BenchFiveBar), as full_arm_pan and bam_fivebar.bench held them on 2026-12-04.

    Five-bar (Craig): ``l1`` J2 -> elbow, ``l2`` elbow -> J4 (the W1 anchor), ``c1`` the crank, ``c2`` the
    coupler, ``shoulder`` C1's axis -> J2's along x, ``elbow`` the elbow lever, ``elbow_offset`` its phase,
    ``closure_branch`` / ``secondary_branch`` the assembly mode (-1 or +1 each).
    Wrist: ``p14`` / ``p17`` the W2 / W3 joint origins (base axes, at the zero pose), the claw's pad line
    ``pad_x``, hinge ``hinge_y``, hinge -> tip ``tip_r``; ``w1_depth`` the W1 anchor in front of the plane;
    ``j1_axis_yz`` J1's axis (plane y, z); ``base_to_plane`` the rows of the plane's axes in base axes."""

    l1: float = 0.240
    l2: float = 0.299658
    c1: float = 0.120
    c2: float = 0.260
    shoulder: float = 0.1375 - 0.0505
    elbow: float = 0.120
    elbow_offset: float = math.pi / 4.0
    closure_branch: int = -1
    secondary_branch: int = -1
    p14: tuple = (-0.0140000979, 0.0600000004, 5.14040444e-05)
    p17: tuple = (-0.0600000004, 0.0140000979, 5.14040444e-05)
    pad_x: float = -0.003914
    hinge_y: float = 0.0555
    tip_r: float = 0.162 - 0.0555
    w1_depth: float = 0.0129
    j1_axis_yz: tuple = (0.0, -0.040)
    base_to_plane: tuple = ((-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, -1.0, 0.0))
    # numpy copies, made once (the source's module constants)
    _p14: np.ndarray = field(init=False, repr=False)
    _p17: np.ndarray = field(init=False, repr=False)
    _b2p: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("closure_branch", "secondary_branch"):
            if getattr(self, name) not in (-1, 1):
                raise ValueError(f"{name} must be -1 or +1")
        object.__setattr__(self, "_p14", np.array(self.p14, dtype=float))
        object.__setattr__(self, "_p17", np.array(self.p17, dtype=float))
        object.__setattr__(self, "_b2p", np.array(self.base_to_plane, dtype=float))

    @classmethod
    def from_bench(cls, bench, **wrist) -> FiveBarPanArm:
        """The five-bar's numbers from a bam_fivebar ``BenchFiveBar`` (or anything with ``five_bar_params`` and the
        two branches), the wrist's from ``wrist`` (defaults: bam_fb_v2)."""

        p = bench.five_bar_params
        return cls(l1=p["L_l1"], l2=p["L_l2"], c1=p["L_c1"], c2=p["L_c2"], shoulder=p["L_shoulder"], elbow=p["L_elbow"],
                   elbow_offset=p["theta_elbow_offset"], closure_branch=int(bench.closure_branch),
                   secondary_branch=int(bench.secondary_branch), **wrist)

    def packed(self) -> np.ndarray:
        """The 30 numbers the C++ twin reads (five_bar_pan.hpp's ``Arm`` order)."""

        return _pack(self)


def _pack(arm: FiveBarPanArm) -> np.ndarray:
    return np.array((arm.l1, arm.l2, arm.c1, arm.c2, arm.shoulder, arm.elbow, arm.elbow_offset, float(arm.closure_branch),
                     float(arm.secondary_branch), *arm.p14, *arm.p17, arm.pad_x, arm.hinge_y, arm.tip_r, arm.w1_depth,
                     *arm.j1_axis_yz, *np.asarray(arm.base_to_plane, dtype=float).reshape(9)), dtype=float)


@dataclass
class PanSolution:
    """One IK answer. ``reached`` False: no pose (``why`` "reach" - the five-bar or J1's axis out of reach,
    ``miss`` how far in m - or "assembly": only the mirrored assembly closes); the pose fields are then NaN.
    Fields as the source's ``PanPose``: J1, the W1 anchor in the arm's plane (x, y), the five-bar's Craig tree
    (j2, j3, c1, c2) and motors (j2, c1), the wrist's joints (W1, W2, W3), gamma = W1 - L2's angle, the grasp
    centre reached (world plane frame), the five-bar's fold margin."""

    reached: bool
    why: str = ""
    miss: float = 0.0
    j1: float = math.nan
    j4: np.ndarray = field(default_factory=lambda: np.full(2, math.nan))
    tree: np.ndarray = field(default_factory=lambda: np.full(4, math.nan))
    motors: np.ndarray = field(default_factory=lambda: np.full(2, math.nan))
    w: np.ndarray = field(default_factory=lambda: np.full(3, math.nan))
    gamma: float = math.nan
    psi: float = math.nan
    theta: float = math.nan
    tcp: np.ndarray = field(default_factory=lambda: np.full(3, math.nan))
    fold_margin: float = math.nan
    tilt: float = 0.0
    family: int = 1
    elbow: int = -1
    shoulder: int = 1

    def __bool__(self) -> bool:
        return self.reached


# ---------------------------------------------------------------------------------------------------- the five-bar (bam_fivebar + five_bar)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _clamp_unit(value: float) -> float:
    return max(-1.0, min(1.0, value))


def rr_ik(L1, L2, x, y, branch: int = -1) -> tuple[float, float, bool]:
    """five_bar.rr_ik: one RR branch by the law of cosines (-1 the original elbow-up, +1 its reflection)."""

    if L1 <= 0.0 or L2 <= 0.0 or branch not in (-1, 1):
        return 0.0, 0.0, False
    d = math.hypot(x, y)
    if d < 1e-12:
        return 0.0, 0.0, False
    if d < abs(L1 - L2) - 1e-12 or d > L1 + L2 + 1e-12:
        return 0.0, 0.0, False
    C = (L1**2 + d**2 - L2**2) / (2.0 * L1 * d)
    B = (L1**2 + L2**2 - d**2) / (2.0 * L1 * L2)
    if C < -1.0 - 1e-12 or C > 1.0 + 1e-12:
        return 0.0, 0.0, False
    if B < -1.0 - 1e-12 or B > 1.0 + 1e-12:
        return 0.0, 0.0, False
    base_angle = math.atan2(y, x)
    c = math.acos(_clamp_unit(C))
    b = math.acos(_clamp_unit(B))
    return base_angle - branch * c, branch * (math.pi - b), True


def _forward_j3_c2(arm: FiveBarPanArm, j2: float, c1: float):
    """five_bar.fk_position + bam_fivebar.forward_pose: motors (j2, c1) -> (j3, c2) wrapped, or None."""

    x_l1 = math.cos(j2) * arm.l1
    y_l1 = math.sin(j2) * arm.l1
    x_c1 = math.cos(c1) * arm.c1
    y_c1 = math.sin(c1) * arm.c1
    x_l1 += arm.shoulder
    theta2, theta_coupler, success = rr_ik(arm.c2, arm.elbow, x_l1 - x_c1, y_l1 - y_c1, arm.closure_branch)
    if not success:
        return None
    c2 = theta2 - c1
    theta3 = theta2 + (math.pi + theta_coupler)
    j3 = (theta3 - (math.pi - arm.elbow_offset)) - j2
    return _wrap(float(j3)), _wrap(float(c2))


def inverse_pose(arm: FiveBarPanArm, j2: float, j3: float):
    """bam_fivebar.inverse_pose: virtual (j2, j3) -> (j2, j3, c1, c2), or None (unreachable, or only in the
    mirrored assembly)."""

    theta_elbow = math.pi + j3 - arm.elbow_offset
    x1 = math.cos(j2) * arm.l1
    y1 = math.sin(j2) * arm.l1
    x2 = x1 + math.cos(j2 + theta_elbow) * arm.elbow
    y2 = y1 + math.sin(j2 + theta_elbow) * arm.elbow
    x2 += arm.shoulder
    c1, _, success = rr_ik(arm.c1, arm.c2, x2, y2, arm.secondary_branch)
    if not success:
        return None
    c1 = _wrap(float(c1))
    check = _forward_j3_c2(arm, float(j2), c1)
    if check is None or abs(_wrap(check[0] - float(j3))) > 1e-7:
        return None
    return float(j2), float(j3), c1, check[1]


def fold_margin(arm: FiveBarPanArm, j2: float, j3: float, c1: float) -> float:
    """bam_fivebar.fold_margins(...).minimum: the nearer of the two folds, normalised to [0, 0.5]."""

    ex, ey = arm.shoulder + arm.l1 * math.cos(j2), arm.l1 * math.sin(j2)
    lever = j2 + j3 + math.pi - arm.elbow_offset
    pin_x, pin_y = ex + arm.elbow * math.cos(lever), ey + arm.elbow * math.sin(lever)
    radius = math.hypot(pin_x, pin_y)
    inner, outer = abs(arm.c1 - arm.c2), arm.c1 + arm.c2
    secondary = min(radius - inner, outer - radius) / (outer - inner)
    elbow_x, elbow_y = arm.shoulder + arm.l1 * math.cos(j2), arm.l1 * math.sin(j2)
    tip_x, tip_y = arm.c1 * math.cos(c1), arm.c1 * math.sin(c1)
    distance = math.hypot(elbow_x - tip_x, elbow_y - tip_y)
    inner, outer = abs(arm.c2 - arm.elbow), arm.c2 + arm.elbow
    closure = min(distance - inner, outer - distance) / (outer - inner)
    return min(secondary, closure)


def five_bar_at(arm: FiveBarPanArm, j4_xy, *, elbow: int = -1):
    """(the closed pose (j2, j3, c1, c2) with J4 at ``j4_xy`` or None, why None: "" | "reach" | "assembly", the
    miss outside the L1/L2 annulus in m): full_arm_pan._five_bar_detail without ``nearest``."""

    x, y = float(j4_xy[0]), float(j4_xy[1])
    d = math.hypot(x - arm.shoulder, y)
    miss = max(abs(arm.l1 - arm.l2) - d, d - (arm.l1 + arm.l2), 0.0)
    j2, j3, success = rr_ik(arm.l1, arm.l2, float(x) - arm.shoulder, float(y), int(elbow))
    if not success:
        return None, "reach", miss
    pose = inverse_pose(arm, _wrap(j2), j3)
    why = "reach" if miss > 0.0 else ("" if pose is not None else "assembly")
    return pose, why, miss


# ---------------------------------------------------------------------------------------------------- the wrist and J1 (full_arm_pan)


def rodrigues(rotvec) -> np.ndarray:
    v = np.asarray(rotvec, dtype=float)
    angle = float(np.linalg.norm(v))
    if angle < 1e-15:
        return np.eye(3)
    k = v / angle
    K = np.array(((0.0, -k[2], k[1]), (k[2], 0.0, -k[0]), (-k[1], k[0], 0.0)))
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def tilt_rotation(belt_rotvec, tilt: float = 1.0) -> np.ndarray:
    """The belt's tilt (base axes, a Rodrigues vector) scaled by ``tilt`` (0: none, 1: the whole of it)."""

    return rodrigues(float(tilt) * np.asarray(belt_rotvec, dtype=float))


def rx(angle) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))


def ry(angle) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))


def claw_world_rotation(psi: float, theta: float, tilt: float = 0.0, lean: float = 0.0, belt_rotvec=None) -> np.ndarray:
    """The claw's axes in base axes (columns) with the grasp-centre bisector down and the moving finger opening
    toward yaw ``psi``; ``lean`` about J1's axis, ``tilt`` of the belt's tilt ``belt_rotvec``."""

    b = np.array((0.0, 0.0, -1.0))
    o = np.array((-math.sin(psi), math.cos(psi), 0.0))
    x = np.cross(b, o)
    h = 0.5 * float(theta)
    y = math.cos(h) * b - math.sin(h) * o
    z = math.sin(h) * b + math.cos(h) * o
    frame = np.column_stack((x, y, z))
    if lean:
        frame = rx(-lean) @ frame
    return frame if not tilt else tilt_rotation(np.zeros(3) if belt_rotvec is None else belt_rotvec, tilt) @ frame


def tcp_in_hs3(arm: FiveBarPanArm, theta: float) -> np.ndarray:
    h = 0.5 * float(theta)
    r = arm.tip_r * math.cos(h)
    return np.array((arm.pad_x, arm.hinge_y + r * math.cos(h), r * math.sin(h)))


def wrist_offset(arm: FiveBarPanArm, gamma: float, w2: float, w3_cad: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """(grasp centre - W1 anchor in the arm's plane axes, the claw's axes in the arm's base axes)."""

    r1 = ry(gamma)
    r2 = r1 @ rx(-w2)
    r3 = r2 @ ry(w3_cad)
    offset = r1 @ arm._p14 + r2 @ arm._p17 + r3 @ tcp_in_hs3(arm, theta)
    return arm._b2p @ offset, r3


def euler_yxy(R: np.ndarray, family: int = 1) -> tuple[float, float, float]:
    """R = Ry(gamma) Rx(-W2) Ry(W3): (gamma, W2, W3) in wrist ``family``."""

    c2 = max(-1.0, min(1.0, float(R[1, 1])))
    w2 = family * math.acos(c2)
    s2 = math.sin(w2)
    if abs(s2) < 1e-12:
        s2 = 1e-12
    gamma = math.atan2(-R[0, 1] / s2, -R[2, 1] / s2)
    w3 = math.atan2(-R[1, 0] / s2, R[1, 2] / s2)
    return gamma, w2, w3


def wrist_for(j1: float, psi: float, theta: float, *, family: int = 1, tilt: float = 0.0, lean: float = 0.0,
              belt_rotvec=None) -> tuple[float, float, float]:
    return euler_yxy(rx(j1) @ claw_world_rotation(psi, theta, tilt, lean, belt_rotvec), family)


def arm_to_world(arm: FiveBarPanArm, point, j1: float) -> np.ndarray:
    p = np.asarray(point, dtype=float)
    y0, z0 = arm.j1_axis_yz
    c, s = math.cos(j1), math.sin(j1)
    dy, dz = p[1] - y0, p[2] - z0
    return np.array((p[0], y0 + c * dy - s * dz, z0 + s * dy + c * dz))


def world_to_arm(arm: FiveBarPanArm, point, j1: float) -> np.ndarray:
    return arm_to_world(arm, point, -j1)


def fk(arm: FiveBarPanArm, j1: float, j4_xy, j2: float, j3: float, w, theta: float, mount_yaw: float = 0.0
       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(grasp centre, bisector unit vector, the claw's opening direction), world plane frame, from J1, the W1
    anchor in the arm's plane, L2's Craig angle (j2 + j3), the wrist's joints and the claw angle; ``mount_yaw``
    the claw's mount on W3's flange (0 or pi)."""

    w1, w2, w3 = (float(v) for v in w)
    gamma = math.remainder(w1 - (float(j2) + float(j3)), TAU)
    offset, r3 = wrist_offset(arm, gamma, w2, w3 + mount_yaw, theta)
    anchor = np.array((float(j4_xy[0]), float(j4_xy[1]), arm.w1_depth))
    tcp = arm_to_world(arm, anchor + offset, j1)
    h = 0.5 * float(theta)
    rotate = arm._b2p @ rx(-j1)
    bisector = rotate @ (r3 @ np.array((0.0, math.cos(h), math.sin(h))))
    opening = rotate @ (r3 @ np.array((0.0, -math.sin(h), math.cos(h))))
    return tcp, bisector / np.linalg.norm(bisector), opening / np.linalg.norm(opening)


def solve(arm: FiveBarPanArm, tcp, psi: float, theta: float, *, mount_yaw: float = 0.0, j1: float | None = None,
          family: int = 1, iterations: int = 12, tilt: float = 0.0, belt_rotvec=None, elbow: int = -1,
          shoulder: int = 1) -> PanSolution:
    """The pose putting the grasp centre at ``tcp`` (world plane x, y, z) with the claw opening toward ``psi`` at
    angle ``theta``, its bisector along the belt's down (``tilt`` of ``belt_rotvec``; plumb with none). ``j1``
    given: J1 held there and the grasp centre's z is whatever the wrist gives. The branch: ``family``, ``elbow``,
    ``shoulder`` (J1 free only). Never judges limits. full_arm_pan._solve_detail (nearest=False), bit for bit."""

    x, y, z = (float(v) for v in tcp)
    mount = float(mount_yaw)
    y0, z0 = arm.j1_axis_yz
    if j1 is None:
        depth, across = y - y0, z - z0
        rho, angle = math.hypot(depth, across), math.atan2(across, depth)

        def residual(a: float) -> tuple[float, tuple]:
            gamma, w2, w3 = wrist_for(a, psi, theta, family=family, tilt=tilt, belt_rotvec=belt_rotvec)
            offset, _ = wrist_offset(arm, gamma, w2, w3, theta)
            dd = (arm.w1_depth + offset[2]) - z0
            y_arm2 = rho * rho - dd * dd
            y_arm = math.sqrt(max(y_arm2, 0.0))
            if shoulder != 1:
                y_arm = -y_arm
                return math.remainder(angle - math.atan2(dd, y_arm) - a, TAU), (gamma, w2, w3, offset, dd, y_arm, y_arm2)
            return angle - math.atan2(dd, y_arm) - a, (gamma, w2, w3, offset, dd, y_arm, y_arm2)

        a0 = angle if shoulder == 1 else math.remainder(angle + math.pi, TAU)
        f0, _ = residual(a0)
        a1 = a0 + f0
        for _ in range(iterations):
            f1, _ = residual(a1)
            if abs(f1) < 1e-13:
                break
            den = f1 - f0
            a2 = a1 - f1 * (a1 - a0) / den if abs(den) > 1e-15 else a1 + f1
            a0, f0, a1 = a1, f1, a2
        j1_value = a1 if shoulder == 1 else math.remainder(a1, TAU)
        _, (gamma, w2, w3_cad, offset, dd, y_arm, y_arm2) = residual(j1_value)
        if y_arm2 <= 0.0:
            return PanSolution(False, "reach", abs(dd) - rho, family=int(family), elbow=int(elbow), shoulder=int(shoulder))
        anchor = np.array((x - offset[0], y0 + y_arm - offset[1]))
    else:
        j1_value = float(j1)
        gamma, w2, w3_cad = wrist_for(j1_value, psi, theta, family=family, tilt=tilt, belt_rotvec=belt_rotvec)
        offset, _ = wrist_offset(arm, gamma, w2, w3_cad, theta)
        target_arm = world_to_arm(arm, np.array((x, y, z)), j1_value)
        anchor = np.array((target_arm[0] - offset[0], target_arm[1] - offset[1]))
    pose, why, miss = five_bar_at(arm, anchor, elbow=elbow)
    if pose is None:
        return PanSolution(False, why, miss, family=int(family), elbow=int(elbow), shoulder=int(shoulder))
    j2, j3, c1, c2 = pose
    w1 = math.remainder(gamma + (j2 + j3), TAU)
    w3 = math.remainder(w3_cad - mount, TAU)
    tcp_world, _, _ = fk(arm, j1_value, anchor, j2, j3, (w1, w2, w3), theta, mount)
    return PanSolution(True, "", 0.0, j1=j1_value, j4=anchor, tree=np.array((j2, j3, c1, c2), dtype=float),
                       motors=np.array((j2, c1)), w=np.array((w1, w2, w3)), gamma=gamma, psi=float(psi), theta=float(theta),
                       tcp=tcp_world, fold_margin=fold_margin(arm, j2, j3, c1), tilt=float(tilt), family=int(family),
                       elbow=int(elbow), shoulder=int(shoulder))


# ---------------------------------------------------------------------------------------------------- the part (the language line's unit)

SOLUTION_FIELDS = 26  # one row of solve_batch: reached, why code, miss, j1, j4 x2, tree x4, motors x2, w x3, gamma, tcp x3, fold, ...
WHY_CODES = ("", "reach", "assembly")


class FiveBarPanIK:
    """The arm's IK and FK as one part: ``FiveBarPanIK(arm)``; ``solve`` / ``fk`` as the module functions, and
    ``solve_batch`` for N targets at once (arrays in, a (N, 26) array out: `solution_row`'s layout). The C++
    twin ``five_bar_pan_cpp.FiveBarPanIKCpp`` has this same outside (robot-sdk.toml ``[[implementations]]``)."""

    language = "python"

    def __init__(self, arm: FiveBarPanArm | None = None) -> None:
        self.arm = arm if arm is not None else FiveBarPanArm()

    def solve(self, tcp, psi: float, theta: float, *, mount_yaw: float = 0.0, j1: float | None = None, family: int = 1,
              iterations: int = 12, tilt: float = 0.0, belt_rotvec=None, elbow: int = -1, shoulder: int = 1) -> PanSolution:
        return solve(self.arm, tcp, psi, theta, mount_yaw=mount_yaw, j1=j1, family=family, iterations=iterations, tilt=tilt,
                     belt_rotvec=belt_rotvec, elbow=elbow, shoulder=shoulder)

    def fk(self, j1: float, j4_xy, j2: float, j3: float, w, theta: float, mount_yaw: float = 0.0):
        return fk(self.arm, j1, j4_xy, j2, j3, w, theta, mount_yaw)

    def solve_batch(self, tcp, psi, theta, *, mount_yaw=0.0, j1=None, family=1, iterations: int = 12, tilt=0.0,
                    belt_rotvec=None, elbow=-1, shoulder=1) -> np.ndarray:
        """N solves: ``tcp`` (N, 3); every other argument a scalar or an (N,) array (``j1`` NaN: free). Returns
        (N, 26) rows (`solution_row`)."""

        rows = _batch_rows(tcp, psi, theta, mount_yaw, j1, family, tilt, elbow, shoulder)
        out = np.empty((len(rows[0]), SOLUTION_FIELDS))
        for i, (p, ps, th, mo, j, fa, ti, el, sh) in enumerate(zip(*rows, strict=True)):
            out[i] = solution_row(self.solve(p, ps, th, mount_yaw=mo, j1=None if math.isnan(j) else j, family=int(fa),
                                             iterations=iterations, tilt=ti, belt_rotvec=belt_rotvec, elbow=int(el),
                                             shoulder=int(sh)))
        return out


def _batch_rows(tcp, psi, theta, mount_yaw, j1, family, tilt, elbow, shoulder):
    tcp = np.asarray(tcp, dtype=float).reshape(-1, 3)
    n = len(tcp)

    def column(value, dtype=float):
        return np.broadcast_to(np.asarray(np.nan if value is None else value, dtype=dtype), (n,))

    return (tcp, column(psi), column(theta), column(mount_yaw), column(j1), column(family), column(tilt), column(elbow),
            column(shoulder))


def solution_row(solution: PanSolution) -> np.ndarray:
    """A `PanSolution` as 26 numbers: reached, why (WHY_CODES index), miss, j1, j4 (2), tree (4), motors (2), w (3),
    gamma, psi, theta, tcp (3), fold_margin, tilt, family, elbow, shoulder."""

    s = solution
    return np.array((float(s.reached), float(WHY_CODES.index(s.why)), s.miss, s.j1, *s.j4, *s.tree, *s.motors, *s.w, s.gamma,
                     s.psi, s.theta, *s.tcp, s.fold_margin, s.tilt, float(s.family), float(s.elbow), float(s.shoulder)),
                    dtype=float)
