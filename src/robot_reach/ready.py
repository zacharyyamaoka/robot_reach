"""Where should the arm wait? A ready or rest pose as a linear weighted sum of a few metrics.

Zach, 2026-12-01: *"generally the output of all of these is a position. there are basically a bunch of
metrics we calculate and then we do a linear weighted sum to evaluate the different poses, and that
gives us a score."* And: *"the hand basically in the middle of the conveyor belt so that its equally
near all the things but also ... high enough to not hit stuff thats freely passing by. and we also want
it clear of the camera ... (maybe we also consider like a lower energy pose although that has lower
weight)"*. Sampling, not gradient descent, for v1.

The entry point is "robot description in, named poses out"::

    poses = ready_poses(robot, workspace, camera=camera)          # {use case: robot_msgs NamedPose}
    poses["ready"].positions, poses["rest"].why

`robot` is an `Arm`, a URDF (path or XML; give `tip_link`), or a robot description with ``to_urdf_string()``;
`workspace` a `Workspace` (where items pass: a surface, its extent, its normal, the items on it); `use_cases`
{name: weights} (default `PRESETS`). Inside, two steps, so the weights are a slider and not a recompute:

1. ``table = measure(arm, zone, camera, candidates(arm, zone))`` — the slow part, done once (offline,
   saved with ``table.save``): candidate joint configurations (IK over a grid of hand positions above
   the zone, plus uniform joint samples for rest-like poses), each measured: where the hand is, the
   lowest arm point over the zone, how much of the zone the arm hides from the camera, the static
   gravity torque, where the tool points, and the gates that do not depend on the use case.
2. ``s = score(table, weights, item_height=...)`` — pure and fast (ms): gates, each metric turned into
   a cost from 0 (best) to 1 (worst), the weighted sum, the ranking. ``s.best`` is the pose.

The metrics (``METRICS``; each a cost 0 best .. 1 worst):

- ``readiness``: mean seconds from the pose to a tool-down hover over each of the zone's pick points
  (every IK branch, two wrist yaws; the fastest; per joint a rest-to-rest trapezoid under the arm's
  velocity / acceleration limits, the slowest joint) — "equally near all the things" in the arm's own
  terms, so an awkward IK branch over a good spot scores badly. Measured once at the zone's
  `item_height` + `hover`. Normalised min..max over the poses that pass.
- ``reach``: mean distance from the hand (TCP) to the zone's pick points at item-top height —
  smallest in the middle of the zone and just above the items: "equally near all the things".
  Normalised min..max over the poses that pass.
- ``clearance``: the gap between the lowest arm point over the zone and the tallest item. A gap under
  ``min_gap`` fails (it would hit a passing item); up to ``clearance`` (the wanted gap) the cost falls
  linearly to 0. Recomputed from ``item_height`` on every score: re-score when the items change.
- ``occlusion``: the fraction of the zone the arm hides from the camera (`goals.occlusion`).
- ``energy``: holding power, W, from the caller's `hold` model (copper loss per motor, a fitted
  comp); without one, the root-sum-square static gravity torque, N·m (copper loss goes as torque²,
  equal motors assumed). Normalised min..max over the poses that pass.
- ``aim``: the angle between the tool's approach axis (+z) and straight down, /180°: ready to grasp
  top-down.

Presets (``PRESETS``, the default use cases): ``ready`` (reach first, then clear of items and camera, a little energy and aim)
and ``rest`` (low energy first, then clear of the belt and camera; reach and aim do not matter).

Gates (pass/fail, before any weight): FK, joint limits, every arm point above ``zone.floor``, the gap
over items, and an approximate self-collision test (the arm's skeleton as a tube of ``self_radius``:
two points far apart along the arm must not meet; plus `Arm.collision` when the arm has one). Not checked: the
path to the pose, collision with anything but the floor and the passing items.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .codes import Code
from .reach import checked_inverse
from .goals import Camera, drive_limits, occlusion_mask, potential, trapezoid_time

METRICS = ("readiness", "reach", "clearance", "occlusion", "energy", "aim")
LABELS = {
    "readiness": "Quick to every item",
    "reach": "Near the items",
    "clearance": "Clear of passing items",
    "occlusion": "Out of the camera's view",
    "energy": "Low holding energy",
    "aim": "Tool pointing down",
}
UNITS = {"readiness": "s", "reach": "mm", "clearance": "mm", "occlusion": "%", "energy": "N·m", "aim": "°"}  # energy: "W" when the table has a power model
READY = {"readiness": 3.0, "reach": 1.0, "clearance": 2.0, "occlusion": 2.0, "energy": 0.5, "aim": 1.0}
REST = {"readiness": 0.0, "reach": 0.0, "clearance": 1.0, "occlusion": 1.0, "energy": 3.0, "aim": 0.0}
PRESETS = {"ready": READY, "rest": REST}
TABLE_SCHEMA = "robot_reach.ready/3"


# =========================================================================== the scene
@dataclass(frozen=True)
class Item:
    """One item in a workspace: its footprint centre in the workspace's own frame (`along`, `across`, m from
    the centre), its size (length along, width across, height up the normal; m) and a name."""

    along: float = 0.0
    across: float = 0.0
    size: tuple[float, float, float] = (0.05, 0.05, 0.05)
    name: str = "item"

    @property
    def height(self) -> float:
        return float(self.size[2])


@dataclass(frozen=True)
class Workspace:
    """Where the work is: a rectangle on a surface (a belt's top, a table), in the arm frame, z up, and the
    items on it.

    `centre` is the middle of the surface; `normal` its up direction (a measured belt is rarely level);
    `length` runs along `along` (the belt's travel, projected into the surface), `width` across it.
    `item_height` is the tallest item passing, measured along the normal (change it and re-`score`); `items`
    (optional, `Item`) are drawn where they are, and the tallest of them raises `item_height`. `floor` is the
    lowest z any arm point may reach (default: the workspace's lowest corner). `grid` points per side sample it.

    WHY one type (Zach, 2026-12-05): the ready pose, the mounting height (`robot_reach.mounting`) and the base
    placement (`robot_reach.placement`'s WorkBox) all ask "where is the work" - a surface with an extent, a
    normal and items on it; they should converge on this (`as_box` gives the box placement measures). Not
    `goals.Workspace`, which is the set of task poses a goal's readiness is timed to."""

    centre: tuple[float, float, float]
    length: float
    width: float
    along: tuple[float, float, float] = (0.0, 1.0, 0.0)
    item_height: float = 0.05
    floor: float | None = None
    grid: int = 7
    name: str = "belt"
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    items: tuple[Item, ...] = ()

    def __post_init__(self):
        items = tuple(i if isinstance(i, Item) else Item(**{**i, "size": tuple(i.get("size", Item.size))}) for i in self.items)  # a saved table's dicts
        object.__setattr__(self, "items", items)
        if items:
            object.__setattr__(self, "item_height", max(float(self.item_height), max(i.height for i in items)))

    def item_centres(self) -> np.ndarray:
        """(n, 3) each item's footprint centre on the surface (arm frame)."""
        a, c = self.axes
        return np.array([np.asarray(self.centre, float) + i.along * a + i.across * c for i in self.items]).reshape(-1, 3)

    def as_box(self, height: float | None = None) -> dict:
        """The workspace as a box (`robot_reach.placement.WorkBox`'s words): size (width across, length along, height) and its
        centre, `height` (default: the tallest item) up from the surface. Exact for a level surface along x / y."""
        h = self.item_height if height is None else float(height)
        return {"size": (self.width, self.length, h), "center": tuple(float(v) for v in np.asarray(self.centre) + 0.5 * h * self.up)}

    @property
    def up(self) -> np.ndarray:
        n = np.asarray(self.normal, float)
        return n / np.linalg.norm(n)

    @property
    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.up
        a = np.asarray(self.along, float)
        a = a - (a @ n) * n
        a /= np.linalg.norm(a)
        return a, np.cross(n, a)  # along, across

    @property
    def floor_z(self) -> float:
        if self.floor is not None:
            return float(self.floor)
        corners = self.points(0.0, grid=2)
        return float(corners[:, 2].min())

    def points(self, lift: float = 0.0, grid: int | None = None) -> np.ndarray:
        """(grid², 3) points over the zone, `lift` above its surface."""
        n = grid or self.grid
        a, c = self.axes
        s = np.linspace(-0.5, 0.5, n)
        L, W = np.meshgrid(s * self.length, s * self.width, indexing="ij")
        return np.asarray(self.centre, float) + L.reshape(-1, 1) * a + W.reshape(-1, 1) * c + lift * self.up

    def local(self, points: np.ndarray) -> np.ndarray:
        """(..., 3) arm frame -> (..., 3) zone frame: (along, across, up from the surface)."""
        a, c = self.axes
        d = np.asarray(points, float) - np.asarray(self.centre, float)
        return np.stack([d @ a, d @ c, d @ self.up], -1)

    def over(self, points: np.ndarray) -> np.ndarray:
        """(..., 3) -> (...,) bool: above the zone's footprint."""
        p = self.local(points)
        return (np.abs(p[..., 0]) <= self.length / 2) & (np.abs(p[..., 1]) <= self.width / 2)


PickZone = Workspace  # WHY kept: the 2026-12-01 name; callers (examples, the bam_fb_v2 binding) still say PickZone


# =========================================================================== candidates
def candidates(arm, zone: PickZone, *, joint_samples: int = 2000, hand_step: float = 0.06, heights: Sequence[float] | None = None,
               margin: float = 0.15, yaws_deg: Sequence[float] = (0.0, 90.0), seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """Candidate joint configurations (Q (N, dof), source per row).

    - ``hand``: every IK branch to a tool-down pose (+z straight down, each yaw in `yaws_deg`) over a
      grid `hand_step` apart covering the zone plus `margin`, at `heights` over the surface (default
      item top + 0.03 .. 0.60 m). This is where ready poses live.
    - ``joint``: `joint_samples` uniform joint samples inside the limits (revolute joints within one
      turn): folded, upright and tucked poses — where rest poses live.
    """
    rng = np.random.default_rng(seed)
    qs, src = [], []
    if arm.ik is not None:
        a, c = zone.axes
        L = np.arange(-(zone.length / 2 + margin), zone.length / 2 + margin + 1e-9, hand_step)
        W = np.arange(-(zone.width / 2 + margin), zone.width / 2 + margin + 1e-9, hand_step)
        H = np.asarray(heights if heights is not None else np.arange(zone.item_height + 0.03, 0.601, hand_step), float)
        P = np.array([np.asarray(zone.centre) + l * a + w * c + h * zone.up for l in L for w in W for h in H])
        T = np.concatenate([tool_down(P, yaw) for yaw in yaws_deg])
        q, code = checked_inverse(arm, T, torque=False)  # the engine's re-checks: limits, FK round trip, collision
        good = code == Code.OK
        qs.append(q[good])
        src += ["hand"] * int(good.sum())
    if joint_samples:
        lo, hi = np.asarray(arm.lower, float), np.asarray(arm.upper, float)
        lo, hi = np.maximum(lo, -math.pi), np.minimum(hi, math.pi)  # one turn: the +-2pi twins are the same posture
        qs.append(lo + rng.random((joint_samples, arm.dof)) * (hi - lo))
        src += ["joint"] * joint_samples
    Q = np.concatenate(qs) if qs else np.zeros((0, arm.dof))
    return Q, src


# =========================================================================== measure (slow, once)
@dataclass(frozen=True, eq=False)
class PoseTable:
    """Every candidate measured; nothing here depends on the weights or the item height.

    q (N, dof) rad; tcp (N, 4, 4); low_over (N,) lowest arm point over the zone's footprint, m above
    its surface (+inf when no part of the arm is over it); low (N,) lowest arm point, z m; occlusion
    (N,) fraction of the zone hidden from the camera; tau (N, dof) static gravity torque N·m; aim_deg
    (N,); ready_s (N,) mean seconds to the zone's hover points; power_w (N,) holding W (NaN: no power model); ok (N,) the use-case-free gates (FK, limits, self-collision); why (N,) the first failed one;
    source (N,) "hand" | "joint"."""

    q: np.ndarray
    tcp: np.ndarray
    low_over: np.ndarray
    low: np.ndarray
    occlusion: np.ndarray
    tau: np.ndarray
    aim_deg: np.ndarray
    ready_s: np.ndarray
    power_w: np.ndarray
    ok: np.ndarray
    why: np.ndarray
    source: np.ndarray
    zone: PickZone
    camera: Camera | None
    joint_names: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    seconds: float = 0.0

    def __len__(self) -> int:
        return len(self.q)

    @property
    def hand(self) -> np.ndarray:
        return self.tcp[:, :3, 3]

    def merge(self, other: PoseTable, note: str = "") -> PoseTable:
        """This table with `other`'s rows appended (same zone and camera: e.g. a local refinement around the picks)."""
        import dataclasses

        arrays = ("q", "tcp", "low_over", "low", "occlusion", "tau", "aim_deg", "ready_s", "power_w", "ok", "why", "source")
        return dataclasses.replace(self, **{k: np.concatenate([getattr(self, k), getattr(other, k)]) for k in arrays},
                                   notes=(*self.notes, *([note] if note else [])), seconds=self.seconds + other.seconds)

    @property
    def energy_unit(self) -> str:
        return "W" if np.isfinite(self.power_w).any() else "N·m"

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"schema": TABLE_SCHEMA, "zone": asdict(self.zone), "camera": None if self.camera is None else asdict(self.camera),
                "joint_names": list(self.joint_names), "notes": list(self.notes), "seconds": self.seconds}
        np.savez_compressed(path, q=self.q, tcp=self.tcp, low_over=self.low_over, low=self.low, occlusion=self.occlusion, tau=self.tau,
                            aim_deg=self.aim_deg, ready_s=self.ready_s, power_w=self.power_w, ok=self.ok, why=self.why.astype(str), source=self.source.astype(str),
                            meta=np.array(json.dumps(meta)))
        return path

    @classmethod
    def load(cls, path) -> PoseTable:
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta.get("schema") != TABLE_SCHEMA:
                raise ValueError(f"{path}: saved as {meta.get('schema')}, expected {TABLE_SCHEMA}")
            zone = Workspace(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta["zone"].items()})
            cam = meta["camera"]
            camera = None if cam is None else Camera(**{k: (tuple(map(tuple, v)) if v and isinstance(v[0], list) else tuple(v)) if isinstance(v, list) else v
                                                         for k, v in cam.items()})
            return cls(q=z["q"], tcp=z["tcp"], low_over=z["low_over"], low=z["low"], occlusion=z["occlusion"], tau=z["tau"],
                       aim_deg=z["aim_deg"], ready_s=z["ready_s"], power_w=z["power_w"], ok=z["ok"], why=z["why"], source=z["source"], zone=zone, camera=camera,
                       joint_names=tuple(meta["joint_names"]), notes=tuple(meta["notes"]), seconds=float(meta["seconds"]))


def gravity_torque(arm, q: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """(N, dof) static gravity torque, N·m: tau = dU/dq by central differences through the arm's own
    point masses (`Arm.mass_points` + `masses`; a URDF arm gets them from its <inertial>s). The torque the
    motors must hold is its negative; only magnitudes are used here."""
    q = np.atleast_2d(np.asarray(q, float))
    if arm.mass_points is None or not len(arm.masses):
        return np.zeros_like(q)
    out = np.zeros_like(q)
    for j in range(q.shape[1]):
        e = np.zeros(q.shape[1])
        e[j] = h
        out[:, j] = (potential(arm, q + e) - potential(arm, q - e)) / (2 * h)
    return out


def self_collision(arm, q: np.ndarray, radius: float = 0.045, arc_min: float | None = None, step: float = 0.02,
                   chunk: int = 512) -> np.ndarray:
    """(N,) bool, approximate: the arm's skeleton as a tube of `radius`. Two skeleton points that are far
    apart *along* the arm (more than `arc_min`, default 3 diameters) but closer than one diameter in space
    are a collision — a folded elbow, a wrist curled back into the forearm. Points every `step` m."""
    q = np.atleast_2d(np.asarray(q, float))
    arc_min = 6 * radius if arc_min is None else arc_min
    out = np.zeros(len(q), bool)
    for start in range(0, len(q), chunk):
        pts = arm.chain(q[start : start + chunk])  # (n, K, 3)
        seg = np.diff(pts, axis=1)
        L = np.linalg.norm(seg, axis=-1)  # (n, K-1), the same for every pose: rigid links
        lengths = np.nanmax(L, axis=0)
        samples, arcs, s0 = [], [], 0.0
        for k, length in enumerate(lengths):
            if not np.isfinite(length) or length < 1e-4:
                continue
            m = max(1, int(math.ceil(length / step)))
            t = np.arange(m) / m
            samples.append(pts[:, k, None, :] + t[None, :, None] * seg[:, k, None, :])
            arcs.append(s0 + t * length)
            s0 += length
        samples.append(pts[:, -1:, :])
        arcs.append(np.array([s0]))
        P = np.concatenate(samples, axis=1)  # (n, M, 3)
        A = np.concatenate(arcs)
        far = np.abs(A[:, None] - A[None, :]) > arc_min  # (M, M)
        ii, jj = np.nonzero(np.triu(far))
        d = np.linalg.norm(P[:, ii] - P[:, jj], axis=-1)
        out[start : start + chunk] = np.any(d < 2 * radius, axis=1)
    return out


def tool_down(points: np.ndarray, yaw_deg: float) -> np.ndarray:
    """(P, 3) -> (P, 4, 4) tool poses at `points`, the tool's +z straight down, turned `yaw_deg` about z."""
    from .generators import frames

    # WHY roll -yaw: `frames_from_axis` turns the frame about its own +z (now pointing down), which is -z in the base
    down = frames.frames_from_axis([(0.0, 0.0, -1.0)], [-math.radians(yaw_deg)])
    points = np.asarray(points, float).reshape(-1, 3)
    return frames.poses(np.repeat(down, len(points), axis=0), points)


def zone_configurations(arm, zone: PickZone, *, hover: float = 0.05, grid: int = 5, yaws_deg: Sequence[float] = (0.0, 90.0)):
    """The joint configurations of a tool-down hover `hover` over the tallest item at each of `grid`²
    zone points: (K, S, dof) and valid (K, S), every IK branch of every yaw side by side."""
    pts = zone.points(zone.item_height + hover, grid)
    qs, oks = [], []
    for yaw in yaws_deg:
        q, code = checked_inverse(arm, tool_down(pts, yaw), torque=False)
        qs.append(q)
        oks.append(code == Code.OK)
    return np.concatenate(qs, axis=1), np.concatenate(oks, axis=1)


def readiness_times(arm, Q: np.ndarray, targets: np.ndarray, valid: np.ndarray, chunk: int = 256) -> tuple[np.ndarray, list[str]]:
    """(N,) mean seconds from each row of Q to the targets (K, S, dof): per target its fastest branch,
    per branch the slowest joint (`goals.trapezoid_time`); NaN when no target is reachable. A joint
    whose range spans two full turns may go either way round (its +-2pi twin is also in range)."""
    vmax, amax, notes = drive_limits(arm)
    span = np.asarray(arm.upper, float) - np.asarray(arm.lower, float)
    wraps = span >= 4 * math.pi - 1e-6
    out = np.full(len(Q), np.nan)
    reach = valid.any(axis=1)
    if not reach.any():
        return out, notes + ["readiness: no zone point is reachable"]
    tq, tv = targets[reach], valid[reach]
    for start in range(0, len(Q), chunk):
        dq = tq[None] - Q[start : start + chunk, None, None, :]  # (n, K, S, dof)
        dq = np.where(wraps, (dq + math.pi) % (2 * math.pi) - math.pi, dq)
        t = trapezoid_time(dq, vmax, amax).max(axis=-1)
        t = np.where(tv[None], t, np.inf).min(axis=2)  # (n, K)
        out[start : start + chunk] = t.mean(axis=1)
    notes.append(f"readiness: {int(reach.sum())} of {len(reach)} hover points reachable; the path between is not checked")
    return out, notes


def measure(arm, zone: PickZone, camera: Camera | None, Q: np.ndarray, source: Sequence[str] | None = None, *, max_per_mesh: int | None = 80,
            self_radius: float | None = 0.045, targets: tuple[np.ndarray, np.ndarray] | None = None,
            gates: Mapping[str, Callable[[np.ndarray], bool]] | None = None,
            hold: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None, chunk: int = 256, progress=None) -> PoseTable:
    """Measure every candidate (module docstring step 1). `max_per_mesh` thins each mesh for the floor /
    clearance test and the camera silhouette (None = every vertex).

    An arm brings its own pieces where the generic ones do not fit (a closed linkage, a measured comp):

    - `self_radius`: the skeleton-tube self-collision test; None skips it (rely on `Arm.collision`).
    - `targets`: (q (K, S, dof), valid (K, S)) the configurations readiness is timed to (an arm
      without IK, or your planner's own hovers); default: the arm's IK to tool-down hovers over the zone.
    - `gates`: {name: q -> passes}, the arm's own rules, run on every candidate that passed the rest.
    - `hold`: q -> (holding W, tau (dof,) N·m), e.g. robot_reach.rest.holding over a RestStudy; the
      energy metric is then that power, and |tau| over `Arm.torque_limits` fails."""
    import time

    t0 = time.perf_counter()
    Q = np.atleast_2d(np.asarray(Q, float))
    n = len(Q)
    source = np.asarray(list(source) if source is not None else ["?"] * n)
    T, code = arm.forward_codes(Q)
    ok = (code == Code.OK) & arm.within_limits(Q)
    why = np.where(code != Code.OK, "fk", np.where(~arm.within_limits(Q), "limits", ""))
    why = why.astype(object)  # WHY object: np.where makes a fixed-width string array and truncates longer gate names
    if self_radius is not None:
        sc = self_collision(arm, Q, self_radius)
        why = np.where((why == "") & sc, "self-collision", why)
    if arm.collision is not None:
        c = np.asarray(arm.collision(Q))
        hit = c.astype(bool) if c.dtype == bool else c != Code.OK
        why = np.where((why == "") & hit, "collision", why)
    ok = why == ""
    low_over = np.full(n, np.inf)
    low = np.full(n, np.nan)
    occ = np.full(n, np.nan)
    region = zone.points(0.0, grid=max(zone.grid * 2, 12))
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        S = arm.surface(Q[sl], max_per_mesh=max_per_mesh)  # (n, P, 3)
        finite = np.all(np.isfinite(S), axis=-1)
        z = np.where(finite, S[..., 2], np.inf)
        low[sl] = z.min(axis=1)
        over = zone.over(S) & finite
        up = zone.local(np.where(finite[..., None], S, 0.0))[..., 2]
        low_over[sl] = np.where(over, up, np.inf).min(axis=1)
        if camera is not None:
            for k in range(S.shape[0]):
                if ok[start + k]:
                    occ[start + k] = float(np.mean(occlusion_mask(camera, region, S[k][finite[k]])))
        if progress:
            progress(f"measured {min(start + chunk, n)} / {n}")
    for name, gate in (gates or {}).items():
        for i in np.flatnonzero(why == ""):
            if not gate(Q[i]):
                why[i] = name
    power = np.full(n, np.nan)
    if hold is not None:
        tau = np.zeros_like(Q)
        for i in np.flatnonzero(why == ""):
            w, t = hold(Q[i])
            power[i], tau[i] = float(w), np.asarray(t, float)
        if arm.torque_limits is not None:
            over = np.any(np.abs(tau) > np.asarray(arm.torque_limits, float), axis=1)
            why = np.where((why == "") & over, "over a torque limit", why)
    else:
        tau = gravity_torque(arm, Q)
    ok = why == ""
    aim = np.degrees(np.arccos(np.clip(-T[:, 2, 2], -1.0, 1.0)))  # tool +z vs world -z
    ws_q, ws_ok = targets if targets is not None else zone_configurations(arm, zone)
    ready_s, rnotes = readiness_times(arm, Q, ws_q, ws_ok)
    notes = [*rnotes, f"{n} candidates: {int((source == 'hand').sum())} from IK over the zone, {int((source == 'joint').sum())} joint samples",
             ("self-collision: the arm's own check only" if self_radius is None else
              f"self-collision: the skeleton as a {1e3 * self_radius:.0f} mm tube; points far apart along the arm may not meet (approximate)"
              + ("" if arm.collision is None else " + the arm's own collision check")),
             *([f"the arm's own gates: {', '.join(gates)}"] if gates else []),
             "energy: " + ("the caller's holding model, W" if hold is not None else "root-sum-square gravity torque, N·m"),
             "not checked: the path to the pose; anything in the cell but the floor and the passing items"]
    if arm.mass_points is None:
        notes.append("torque: the arm has no masses, so every pose holds 0 N·m")
    return PoseTable(q=Q, tcp=T, low_over=low_over, low=low, occlusion=occ, tau=tau, aim_deg=aim, ready_s=ready_s, power_w=power, ok=ok, why=why.astype(str), source=source,
                     zone=zone, camera=camera, joint_names=tuple(arm.joint_names), notes=tuple(notes), seconds=time.perf_counter() - t0)


# =========================================================================== score (fast, pure)
@dataclass(frozen=True, eq=False)
class Scores:
    """One scoring of a table. raw / cost: metric -> (N,); cost 0 best .. 1 worst (NaN where failed).
    total (N,) = 1 - Σ w·cost / Σ w, in 0..1, higher is better, NaN where failed. order: passing rows,
    best first. why (N,): the first gate failed ("" = passed)."""

    weights: dict
    item_height: float
    clearance: float
    passed: np.ndarray
    why: np.ndarray
    raw: dict
    cost: dict
    total: np.ndarray
    order: np.ndarray
    norm: dict = field(default_factory=dict)
    energy_unit: str = "N·m"

    @property
    def best(self) -> int | None:
        return int(self.order[0]) if len(self.order) else None

    def failures(self) -> dict[str, int]:
        keys, counts = np.unique(self.why[~self.passed], return_counts=True)
        return dict(sorted(zip(map(str, keys), map(int, counts)), key=lambda kv: -kv[1]))

    def row(self, i: int) -> dict:
        """One pose's numbers, human units: metric -> {value, unit, cost, weight, share of the score}."""
        wsum = sum(self.weights.values()) or 1.0
        out = {}
        for m in METRICS:
            v = float(self.raw[m][i])
            shown = {"readiness": v, "reach": 1e3 * v, "clearance": 1e3 * v, "occlusion": 100 * v, "energy": v, "aim": v}[m]
            c = float(self.cost[m][i])
            w = float(self.weights.get(m, 0.0))
            out[m] = {"value": shown, "unit": self.energy_unit if m == "energy" else UNITS[m], "cost": c, "weight": w, "penalty": w * c / wsum}
        return out


def item_distances(table: PoseTable, i: int, item_height: float, grid: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(the zone's pick points at item-top height (P, 3), the hand's distance to each (P,) m) for row i."""
    pts = table.zone.points(item_height, grid)
    return pts, np.linalg.norm(pts - table.hand[i], axis=1)


def score(table: PoseTable, weights: Mapping[str, float], *, item_height: float | None = None, clearance: float = 0.05,
          min_gap: float = 0.0, anchors: Mapping[str, tuple[float, float]] | None = None) -> Scores:
    """Module docstring step 2: gates, costs, the weighted sum, the ranking. Pure; ~ms per 10k rows.

    `item_height` defaults to the zone's. `clearance` is the gap over the tallest item at which the
    clearance cost reaches 0; a gap under `min_gap` fails. `anchors` {metric: (best, worst)} in the metric's
    raw unit (readiness s, reach m, energy W or N·m, occlusion fraction, aim deg) replace the min..max over
    the passing poses: fix them before looking, or a few watts at the low end vanish in a range that runs
    to 40 W."""
    for k in weights:
        if k not in METRICS:
            raise ValueError(f"weights: {k!r} is not one of {METRICS}")
    h = table.zone.item_height if item_height is None else float(item_height)
    zone = table.zone
    why = table.why.astype(object).copy()
    floor_bad = table.low < zone.floor_z - 1e-6
    why = np.where((why == "") & floor_bad, "below the floor", why)
    gap = table.low_over - h
    why = np.where((why == "") & (gap < min_gap), "hits passing items", why)
    if float(weights.get("readiness", 0.0)) > 0:
        why = np.where((why == "") & ~np.isfinite(table.ready_s), "cannot reach the zone", why)
    if table.camera is not None:
        why = np.where((why == "") & ~np.isfinite(table.occlusion), "not measured", why)
    passed = why == ""

    pts = zone.points(h)
    reach = np.linalg.norm(table.hand[:, None, :] - pts[None], axis=-1).mean(axis=1)
    energy = table.power_w if np.isfinite(table.power_w).any() else np.sqrt((table.tau**2).sum(axis=1))
    energy = np.nan_to_num(energy, nan=np.inf)
    occ = np.nan_to_num(table.occlusion, nan=0.0) if table.camera is not None else np.zeros(len(table))
    ready = np.nan_to_num(table.ready_s, nan=np.inf)
    raw = {"readiness": table.ready_s, "reach": reach, "clearance": np.where(np.isfinite(gap), gap, np.inf), "occlusion": occ, "energy": energy, "aim": table.aim_deg}

    def minmax(x):
        if not passed.any():
            return (0.0, 1.0)
        lo, hi = float(np.min(x[passed])), float(np.max(x[passed]))
        return (lo, hi if hi > lo else lo + 1.0)

    norm = {"readiness": minmax(ready), "reach": minmax(reach), "energy": minmax(energy), "occlusion": (0.0, 1.0), "aim": (0.0, 180.0)}
    for k, (best, worst) in (anchors or {}).items():
        if k not in norm:
            raise ValueError(f"anchors: {k!r} cannot be anchored (one of {sorted(norm)})")
        norm[k] = (float(best), float(worst))

    def scaled(k, x):
        lo, hi = norm[k]
        return (x - lo) / (hi - lo)

    cost = {
        "readiness": scaled("readiness", ready),
        "reach": scaled("reach", reach),
        "clearance": np.clip((clearance - gap) / max(clearance, 1e-9), 0.0, 1.0) if clearance > 0 else np.zeros(len(table)),
        "occlusion": scaled("occlusion", occ),
        "energy": scaled("energy", energy),
        "aim": scaled("aim", table.aim_deg),
    }
    cost = {k: np.where(passed, np.clip(v, 0.0, 1.0), np.nan) for k, v in cost.items()}
    w = {m: float(weights.get(m, 0.0)) for m in METRICS}
    wsum = sum(w.values())
    total = 1.0 - sum(w[m] * cost[m] for m in METRICS) / wsum if wsum > 0 else np.where(passed, 1.0, np.nan)
    total = np.where(passed, total, np.nan)
    idx = np.flatnonzero(passed)
    order = idx[np.argsort(-total[idx], kind="stable")]
    return Scores(weights=w, item_height=h, clearance=clearance, passed=passed, why=why.astype(str), raw=raw, cost=cost, total=total,
                  order=order, norm=norm, energy_unit=table.energy_unit)


# =========================================================================== one call
@dataclass(frozen=True)
class ReadyPose:
    """The answer: the joint configuration, the hand pose and the numbers behind it."""

    q: np.ndarray
    tcp: np.ndarray
    score: float
    values: dict
    joint_names: tuple[str, ...]

    def joint_deg(self) -> dict[str, float]:
        return {n: round(math.degrees(v), 2) for n, v in zip(self.joint_names, self.q)}


def pick(table: PoseTable, scores: Scores, rank: int = 0) -> ReadyPose | None:
    if rank >= len(scores.order):
        return None
    i = int(scores.order[rank])
    return ReadyPose(q=table.q[i].copy(), tcp=table.tcp[i].copy(), score=float(scores.total[i]), values=scores.row(i),
                     joint_names=table.joint_names)


def ready_pose(arm, zone: PickZone, camera: Camera | None, weights: Mapping[str, float] | str = "ready", *, joint_samples: int = 2000,
               table: PoseTable | None = None, **score_kw) -> ReadyPose | None:
    """Arm + zone + camera + weights (or a preset name) -> the best sampled pose. Pass a saved `table` to
    skip the sampling."""
    w = PRESETS[weights] if isinstance(weights, str) else weights
    if table is None:
        Q, src = candidates(arm, zone, joint_samples=joint_samples)
        table = measure(arm, zone, camera, Q, src)
    return pick(table, score(table, w, **score_kw))


def remeasure_scene(arm, table: PoseTable, *, zone: Workspace | None = None, camera: Camera | None = None, rows=None,
                    max_per_mesh: int | None = 80, chunk: int = 256, progress=None) -> PoseTable:
    """The table with its scene-dependent numbers measured again for a changed `zone` and / or `camera` (the viewer's "re-measure
    for this scene"): the lowest point over the zone and the camera's occlusion, on `rows` (default: the rows that pass the
    use-case-free gates). Readiness (timed to the old zone's hovers), torque and the gates are kept: say so where it matters."""
    import dataclasses
    import time

    t0 = time.perf_counter()
    zone = zone or table.zone
    camera = camera if camera is not None else table.camera
    rows = np.flatnonzero(table.ok) if rows is None else np.asarray(rows, int)
    low_over, low, occ = table.low_over.copy(), table.low.copy(), table.occlusion.copy()
    region = zone.points(0.0, grid=max(zone.grid * 2, 12))
    for start in range(0, len(rows), chunk):
        idx = rows[start : start + chunk]
        S = arm.surface(table.q[idx], max_per_mesh=max_per_mesh)
        finite = np.all(np.isfinite(S), axis=-1)
        low[idx] = np.where(finite, S[..., 2], np.inf).min(axis=1)
        over = zone.over(S) & finite
        up = zone.local(np.where(finite[..., None], S, 0.0))[..., 2]
        low_over[idx] = np.where(over, up, np.inf).min(axis=1)
        if camera is not None:
            for k, i in enumerate(idx):
                occ[i] = float(np.mean(occlusion_mask(camera, region, S[k][finite[k]])))
        if progress:
            progress(f"re-measured {min(start + chunk, len(rows))} / {len(rows)}")
    note = f"scene re-measured on {len(rows)} rows (zone {zone.name}, camera {None if camera is None else camera.name}); readiness kept from the first zone"
    return dataclasses.replace(table, zone=zone, camera=camera, low_over=low_over, low=low, occlusion=occ, notes=(*table.notes, note),
                               seconds=table.seconds + time.perf_counter() - t0)


def as_arm(robot, *, tip_link: str | None = None, base_link: str | None = None, **kw):
    """An `Arm` from a robot description: an `Arm` as is; a URDF path or XML text (``tip_link``: the tool link, default the
    deepest leaf); or anything with ``to_urdf_string()`` (a bam_robot_descriptions RobotDescription)."""
    from .arm import Arm

    if isinstance(robot, Arm):
        return robot
    from .urdf import arm_from_description, arm_from_urdf, chains

    if tip_link is None:
        found = chains(robot)
        if not found:
            raise ValueError("as_arm: the description has no movable chain")
        base_link, tip_link, _ = max(found, key=lambda c: c[2]) if base_link is None else next(c for c in found if c[0] == base_link)
    kw.setdefault("meshes", True)
    if hasattr(robot, "to_urdf_string"):
        return arm_from_description(robot, tip_link, base_link, **kw)
    return arm_from_urdf(robot, tip_link, base_link, **kw)


def ready_poses(robot, workspace: Workspace, use_cases: Mapping[str, Mapping[str, float]] | None = None, *, camera: Camera | None = None,
                table: PoseTable | None = None, group: str = "arm", joint_samples: int = 2000, anchors: Mapping[str, Mapping] | None = None,
                tip_link: str | None = None, measure_kw: Mapping | None = None, **score_kw) -> dict:
    """Robot description in, named poses out: {use case: robot_msgs NamedPose} (its `why` carries the score and the numbers).

    `robot`: see `as_arm`. `workspace`: where the items pass (`Workspace`). `use_cases`: {name: weights} (default PRESETS).
    `camera`: the overhead camera (occlusion), or None. `table`: a measured table to reuse (skips sampling and measuring);
    `anchors` {use case: {metric: (best, worst)}}; `measure_kw` to `measure` (an arm's own targets, gates, hold); the rest to
    `score`. A use case no candidate passes is left out."""
    from robot_msgs.manipulation import NamedPose

    arm = as_arm(robot, tip_link=tip_link)
    if table is None:
        Q, src = candidates(arm, workspace, joint_samples=joint_samples)
        table = measure(arm, workspace, camera, Q, src, **dict(measure_kw or {}))
    out = {}
    for name, w in (use_cases or PRESETS).items():
        p = pick(table, score(table, w, anchors=(anchors or {}).get(name), **score_kw))
        if p is None:
            continue
        nums = ", ".join(f"{m} {v['value']:.3g} {v['unit']}" for m, v in p.values.items())
        out[name] = NamedPose(name=name, group=group, joint_names=tuple(p.joint_names), positions=np.asarray(p.q, float),
                              why=f"robot_reach.ready: best of {len(table)} candidates under {dict(w)}; score {p.score:.3f}; {nums}",
                              description=f"ready pose for '{name}' over {workspace.name}")
    return out


__all__ = ["Item", "LABELS", "METRICS", "PRESETS", "READY", "REST", "PickZone", "Workspace", "as_arm", "ready_poses", "remeasure_scene", "PoseTable", "ReadyPose", "Scores", "candidates",
           "gravity_torque", "item_distances", "measure", "readiness_times", "tool_down", "zone_configurations", "pick", "ready_pose", "score", "self_collision"]
