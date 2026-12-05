"""Robot mounting height: how high to mount a planar arm over a conveyor belt so the whole belt is reachable
and far from singularities.

WHY (Zach, 2026-12-01): picks fail on objects at the edge of the belt because the five-bar nears a
singularity there - "I basically need to better position the arm relative to the workspace". Distance
along the belt does not matter; the cross-belt position is set by hand (default: the centre of the arm's
workspace) and this picks the height.

The seam is a `PlaneMap`: the arm's working plane (the cross-belt / vertical plane) sampled once on a grid,
each cell either reachable (``ok``, under the arm's own admission rules) or not, with one or more margin
layers in [0, 1] (0 = singular). Any arm can produce one; robot-specific adapters (BAM's bam_fb_v2 lives in
bam_ws ``docs/robot_mounting_height/``) write it with `PlaneMap.save`, and `plane_map_from_arm` builds one
from any planar `Arm` here. Everything after the map is pure numpy and fast, so the viewer re-sweeps on every
slider move.

Frame: ``across`` (m, horizontal, in the arm's plane) and ``up`` (m, vertical, +up), both from the arm's
mounting origin (for BAM's five-bar: the crank motor's axis). The belt's top is at ``up = -depth``.

Scoring one depth: TCP targets on a grid across the belt (``width`` wide, centred at ``centre``, less
``edge_inset`` each side) and up from the belt top to ``item_height`` over it (the tops of the items that
pass). ``coverage`` = fraction of targets reachable; ``covered_width`` = the widest belt (same centre) whose
every target is reachable; ``worst`` = the smallest margin over the reachable targets; ``mean`` likewise.
The best depth has the most coverage, then the largest worst margin, then the largest mean - the worst
target is what fails a pick, so it leads. WHY worst over the *reachable* targets: on BAM's five-bar no depth
reaches all 450 mm of the belt, and a worst of 0 everywhere would rank nothing.

Superseded (2026-12-05) by `robot_reach.placement` for any arm with a saved reach result (6-DoF base pose, box
workspace, workspace kinds, the real arm). Kept as the 2-D special case for adapters that only write a `PlaneMap`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "robot_reach/plane_map/1"


@dataclass(frozen=True, eq=False)
class PlaneMap:
    """The arm's working plane on a grid. ``ok`` and every layer are ``(len(up), len(across))``.

    - `layers`: name -> margin in [0, 1] (1 = best, 0 = singular), NaN or anything where not ``ok``.
      The first layer is the default score.
    - `skeleton`: optional ``(len(up), len(across), K, 2)`` (across, up) points of the arm's links posed to
      reach each cell (NaN where not ok), drawn as one polyline per row of `skeleton_links`.
    - `skeleton_links`: index chains into K, e.g. ((0, 1, 2), (3, 4, 2)) for a five-bar's two legs.
    - `reference`: named depths worth comparing (e.g. {"rig as built": 0.615}), m below the origin.
    - `reference_centre`: the belt centre (across) those references were built with, if known.
    - `meta`: free JSON (arm name, admission rule, where it was computed)."""

    across: np.ndarray
    up: np.ndarray
    ok: np.ndarray
    layers: dict[str, np.ndarray]
    skeleton: np.ndarray | None = None
    skeleton_links: tuple[tuple[int, ...], ...] = ()
    reference: dict[str, float] = field(default_factory=dict)
    reference_centre: float | None = None
    meta: dict = field(default_factory=dict)

    @property
    def step(self) -> float:
        return float(min(np.diff(self.across).mean(), np.diff(self.up).mean()))

    @property
    def layer_names(self) -> tuple[str, ...]:
        return tuple(self.layers)

    # ----------------------------------------------------------------------------------------- sampling
    def _index(self, across: np.ndarray, up: np.ndarray):
        fx = (np.asarray(across, float) - self.across[0]) / (self.across[1] - self.across[0])
        fy = (np.asarray(up, float) - self.up[0]) / (self.up[1] - self.up[0])
        inside = (fx >= 0) & (fx <= len(self.across) - 1) & (fy >= 0) & (fy <= len(self.up) - 1)
        fx = np.clip(fx, 0, len(self.across) - 1 - 1e-9)
        fy = np.clip(fy, 0, len(self.up) - 1 - 1e-9)
        ix, iy = fx.astype(int), fy.astype(int)
        return ix, iy, fx - ix, fy - iy, inside

    def sample(self, across, up, layer: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(ok, margin) at arbitrary points. Bilinear on the margin; ``ok`` only where all four
        neighbouring cells are ok (WHY conservative: a target between a reachable and an unreachable cell
        is not promised). Outside the map: not ok, margin 0."""
        layer = layer or self.layer_names[0]
        ix, iy, tx, ty, inside = self._index(across, up)
        ok = inside & self.ok[iy, ix] & self.ok[iy, ix + 1] & self.ok[iy + 1, ix] & self.ok[iy + 1, ix + 1]
        m = np.where(self.ok, np.nan_to_num(self.layers[layer], nan=0.0), 0.0)
        v = (m[iy, ix] * (1 - tx) * (1 - ty) + m[iy, ix + 1] * tx * (1 - ty) + m[iy + 1, ix] * (1 - tx) * ty
             + m[iy + 1, ix + 1] * tx * ty)
        return ok, np.where(ok, v, 0.0)

    def pose_at(self, across: float, up: float) -> np.ndarray | None:
        """The skeleton (K, 2) of the nearest ok cell to (across, up), or None."""
        if self.skeleton is None:
            return None
        ix = int(np.clip(np.rint((across - self.across[0]) / (self.across[1] - self.across[0])), 0, len(self.across) - 1))
        iy = int(np.clip(np.rint((up - self.up[0]) / (self.up[1] - self.up[0])), 0, len(self.up) - 1))
        if self.ok[iy, ix]:
            return self.skeleton[iy, ix]
        ys, xs = np.nonzero(self.ok)
        if len(xs) == 0:
            return None
        k = np.argmin((self.across[xs] - across) ** 2 + (self.up[ys] - up) ** 2)
        return self.skeleton[ys[k], xs[k]]

    # ----------------------------------------------------------------------------------------- io
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = {"schema": SCHEMA, "layers": list(self.layers), "skeleton_links": [list(c) for c in self.skeleton_links],
                  "reference": self.reference, "reference_centre": self.reference_centre, "meta": self.meta}
        arrays = {"across": self.across, "up": self.up, "ok": self.ok, "header": np.array(json.dumps(header))}
        arrays.update({f"layer_{i}": v for i, v in enumerate(self.layers.values())})
        if self.skeleton is not None:
            arrays["skeleton"] = self.skeleton.astype(np.float32)
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> PlaneMap:
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
            if header.get("schema") != SCHEMA:
                raise ValueError(f"{path}: schema {header.get('schema')!r}, expected {SCHEMA!r}")
            return cls(across=z["across"], up=z["up"], ok=z["ok"].astype(bool),
                       layers={n: z[f"layer_{i}"] for i, n in enumerate(header["layers"])},
                       skeleton=z["skeleton"].astype(float) if "skeleton" in z else None,
                       skeleton_links=tuple(tuple(c) for c in header["skeleton_links"]),
                       reference={k: float(v) for k, v in header["reference"].items()},
                       reference_centre=header.get("reference_centre"), meta=header["meta"])


# --------------------------------------------------------------------------------------------- the belt
@dataclass(frozen=True)
class Belt:
    """The cross-section the arm must cover. Metres. ``centre`` is the belt's middle, across."""

    width: float = 0.45
    item_height: float = 0.065
    centre: float = 0.0
    edge_inset: float = 0.0
    n_across: int = 61
    n_up: int = 5

    def targets(self, depth: float) -> tuple[np.ndarray, np.ndarray]:
        """(across, up) of every TCP target, each (n_up, n_across)."""
        half = max(self.width / 2 - self.edge_inset, 0.0)
        xs = self.centre + np.linspace(-half, half, self.n_across)
        ys = -depth + np.linspace(0.0, self.item_height, self.n_up)
        return np.meshgrid(xs, ys)


@dataclass(frozen=True)
class DepthScore:
    depth: float  # m, belt top below the origin
    coverage: float  # fraction of targets reachable
    covered_width: float  # m, the widest belt (same centre) whose every target is reachable
    worst: float  # smallest margin over the reachable targets (0 if none)
    mean: float  # mean margin over the reachable targets
    worst_at: tuple[float, float]  # (across, up) of the worst reachable target

    def key(self) -> tuple[float, float, float]:
        return (round(self.coverage, 9), self.worst, self.mean)


def score_depth(plane: PlaneMap, belt: Belt, depth: float, layer: str | None = None) -> DepthScore:
    xs, ys = belt.targets(depth)
    ok, m = plane.sample(xs, ys, layer)
    if not ok.any():
        return DepthScore(float(depth), 0.0, 0.0, 0.0, 0.0, (float("nan"), float("nan")))
    masked = np.where(ok, m, np.inf)
    k = np.unravel_index(int(np.argmin(masked)), m.shape)
    # covered width: the columns are symmetric about the centre; walk out from the middle while both sides hold
    col_ok = ok.all(axis=0)
    mid, n = belt.n_across // 2, belt.n_across
    half_cols = 0
    while half_cols <= mid and col_ok[mid - half_cols] and col_ok[n - 1 - mid + half_cols]:
        half_cols += 1
    pitch = (xs[0, -1] - xs[0, 0]) / max(n - 1, 1)
    covered = 0.0 if half_cols == 0 else float(min(belt.width, (2 * (half_cols - 1) + (n % 2 == 0)) * pitch + 2 * belt.edge_inset))
    return DepthScore(float(depth), float(ok.mean()), covered, float(m[ok].min()), float(m[ok].mean()), (float(xs[k]), float(ys[k])))


def target_margins(plane: PlaneMap, belt: Belt, depth: float, layer: str | None = None):
    """(across, up, ok, margin) flat arrays of every target at one depth, for drawing."""
    xs, ys = belt.targets(depth)
    ok, m = plane.sample(xs, ys, layer)
    return xs.ravel(), ys.ravel(), ok.ravel(), m.ravel()


def depth_range(plane: PlaneMap, belt: Belt, step: float = 0.0025) -> np.ndarray:
    """Every belt depth whose targets fit inside the map's vertical extent."""
    lo = -plane.up[-1] + belt.item_height
    hi = -plane.up[0]
    return np.arange(np.ceil(lo / step) * step, hi + 1e-12, step)


def sweep(plane: PlaneMap, belt: Belt, depths: np.ndarray | None = None, layer: str | None = None) -> list[DepthScore]:
    depths = depth_range(plane, belt) if depths is None else depths
    return [score_depth(plane, belt, float(d), layer) for d in depths]


def best(scores: list[DepthScore]) -> DepthScore:
    return max(scores, key=DepthScore.key)


def workspace_centre(plane: PlaneMap) -> float:
    """The middle (across) of the arm's widest reachable horizontal run at any height: the default belt
    centre ("as close to the center as possible", Zach 2026-12-01). WHY the widest run: that row is where a
    belt of the most width fits, so its middle is the arm's natural centre line across."""
    best_len, best_mid = -1, float(plane.across.mean())
    for row in plane.ok:
        padded = np.concatenate([[False], row, [False]]).astype(int)
        edges = np.flatnonzero(np.diff(padded))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a > best_len:
                best_len, best_mid = b - a, float((plane.across[a] + plane.across[b - 1]) / 2)
    return best_mid


# --------------------------------------------------------------------------------------------- from an Arm
def plane_map_from_arm(arm, across: np.ndarray, up: np.ndarray, *, hanging: bool = False, h: float = 1e-5) -> PlaneMap:
    """A `PlaneMap` for any position-only arm in the x-z plane (robot_reach.robots.planar): IK at every cell,
    every OK solution re-checked by FK, the best branch kept. Layer ``dexterity`` = the inverse condition
    number of d(tool x, z)/d(q) (0 at either kind of singularity: a leg straight, or a parallel linkage
    folded, where it blows up). ``hanging`` mounts the arm upside down (up = -z), i.e. reaching down to a belt."""
    X, U = np.meshgrid(np.asarray(across, float), np.asarray(up, float))
    z = -U if hanging else U
    n = X.size
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 3], T[:, 2, 3] = X.ravel(), z.ravel()
    q, code = arm.ik(T)
    from .codes import Code

    def pos(qs):
        out = arm.fk(qs)
        Tq = out[0] if isinstance(out, tuple) else out
        return Tq[:, [0, 2], 3]

    lower, upper = np.asarray(arm.lower), np.asarray(arm.upper)
    dex = np.zeros((n, q.shape[1]))
    for s in range(q.shape[1]):
        qs = q[:, s]
        good = (code[:, s] == int(Code.OK)) & np.all((qs >= lower) & (qs <= upper), axis=1)
        p0 = pos(qs)
        good &= np.isfinite(p0).all(1) & (np.abs(p0 - np.stack([X.ravel(), z.ravel()], 1)).max(1) < 1e-6)
        J = np.zeros((n, 2, qs.shape[1]))
        for j in range(qs.shape[1]):
            dq = np.zeros_like(qs)
            dq[:, j] = h
            J[:, :, j] = (pos(qs + dq) - pos(qs - dq)) / (2 * h)
        sv = np.linalg.svd(np.nan_to_num(J), compute_uv=False)
        dex[:, s] = np.where(good, sv[:, -1] / np.maximum(sv[:, 0], 1e-12), -1.0)
    pick = np.argmax(dex, axis=1)
    d = dex[np.arange(n), pick]
    ok = d >= 0
    skeleton, links = None, ()
    if arm.skeleton is not None:
        sk = arm.skeleton(q[np.arange(n), pick])[:, :, [0, 2]].copy()
        if hanging:
            sk[..., 1] *= -1
        sk[~ok] = np.nan
        skeleton = sk.reshape(X.shape + sk.shape[1:])
        links = (tuple(range(sk.shape[1])),)
    return PlaneMap(across=np.asarray(across, float), up=np.asarray(up, float), ok=ok.reshape(X.shape),
                    layers={"dexterity": np.clip(d, 0, 1).reshape(X.shape)}, skeleton=skeleton, skeleton_links=links,
                    meta={"arm": arm.name, "source": "robot_reach.mounting.plane_map_from_arm", "hanging": hanging})
