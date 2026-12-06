"""Why a point or an IK answer fails, read from the codes a reach map already stores: no IK is run here.

    from robot_reach.failures import dominant_failure, failure_rgb, reason_text
    reason = dominant_failure(reach.code)                 # (P,) one failure per point, "closest to working" first
    reason_text(Code.JOINT_LIMIT)                         # "JOINT_LIMITS: outside joint limits"

WHY a failure palette apart from `codes.CODE_COLORS` (docs/proposals/invalid_points, proposal 1, accepted 2026-12-06):
CODE_COLORS paints NO_SOLUTION, JOINT_LIMIT and FK_FAIL near-white on purpose ("white means empty"). On a view whose
whole point is the failures, three reasons would then look like empty space. Here NO_SOLUTION stays light grey (the arm
cannot get there: genuinely empty) and every other reason gets a saturated colour (Okabe-Ito where it can).
"""

from __future__ import annotations

import numpy as np

from .codes import CODE_LABELS, Code

FAILURE_COLORS: dict[Code, tuple[int, int, int]] = {
    Code.NO_SOLUTION: (205, 205, 205),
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

# "Closest to working" first: the reason you would fix to get the point back (plots._dominant_failure's order).
CLOSEST_FIRST: tuple[Code, ...] = (Code.SINGULAR, Code.TORQUE_LIMIT, Code.SELF_COLLISION, Code.ENVIRONMENT_COLLISION,
                                   Code.COLLISION, Code.EXCLUDED, Code.JOINT_LIMIT, Code.FK_MISMATCH, Code.FK_FAIL,
                                   Code.NO_SOLUTION)
RULES = ("closest", "most common")
FAILING = ("unreachable", "any failing orientation")


def dominant_failure(code: np.ndarray, rule: str = "closest") -> np.ndarray:
    """(P, O, S) or (P, K) codes -> (P,) one failure per row. "closest": the reason nearest to working found anywhere in
    the row (`CLOSEST_FIRST`); "most common": the reason most answers ended on. OK and PAD never count; a row with no
    failure at all gets NO_SOLUTION."""
    code = np.asarray(code)
    P = code.shape[0]
    flat = code.reshape(P, int(np.prod(code.shape[1:])))
    if rule == "closest":
        out = np.full(P, int(Code.NO_SOLUTION), np.int8)
        for c in reversed(CLOSEST_FIRST):
            out[np.any(flat == c, axis=1)] = c
        return out
    if rule != "most common":
        raise ValueError(f"rule {rule!r}: one of {RULES}")
    counts = np.stack([np.sum(flat == c, axis=1) for c in CLOSEST_FIRST], axis=1)
    out = np.asarray(CLOSEST_FIRST, np.int8)[np.argmax(counts, axis=1)]
    out[counts.sum(axis=1) == 0] = Code.NO_SOLUTION
    return out


def failing_points(reach, which: str = "unreachable", rule: str = "closest") -> tuple[np.ndarray, np.ndarray]:
    """(idx (n,), reason (n,)): the points that fail and the reason each is coloured by. "unreachable": no orientation
    works there. "any failing orientation": also reachable points that lose some orientations, judged only on the
    orientations that fail."""
    works = reach.valid_mask  # (P, O)
    if which == "unreachable":
        idx = np.nonzero(~works.any(axis=1))[0]
        return idx, dominant_failure(reach.code[idx], rule)
    if which != "any failing orientation":
        raise ValueError(f"which {which!r}: one of {FAILING}")
    idx = np.nonzero(~works.all(axis=1))[0]
    code = reach.code[idx].copy()
    code[works[idx]] = Code.PAD  # judge only the orientations that fail there
    return idx, dominant_failure(code, rule)


def failure_rgb(codes) -> np.ndarray:
    """(...) codes -> (..., 3) uint8 in the failure palette (OK green, anything unknown grey)."""
    codes = np.asarray(codes)
    out = np.full(codes.shape + (3,), 200, np.uint8)
    out[codes == Code.OK] = (46, 160, 67)
    for c, rgb in FAILURE_COLORS.items():
        out[codes == int(c)] = rgb
    return out


def failure_name(code) -> str:
    """The robot_msgs `IKFailure` name of a code (`JOINT_LIMITS`), or the robot_reach name for OK / PAD / EXCLUDED."""
    code = Code(int(code))
    return code.failure.name if code.failure is not None else code.name


def reason_text(code) -> str:
    """``"JOINT_LIMITS: outside joint limits"``: the robot_msgs IKFailure name, then plain words."""
    code = Code(int(code))
    return f"{failure_name(code)}: {CODE_LABELS[code]}"


__all__ = ["CLOSEST_FIRST", "FAILING", "FAILURE_COLORS", "RULES", "dominant_failure", "failing_points", "failure_name",
           "failure_rgb", "reason_text"]
