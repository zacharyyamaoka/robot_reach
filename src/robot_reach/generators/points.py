"""Point generators: lattices, posed boxes, spheres and shells, shapes fitted around a cloud. Pure numpy.

| here                  | robot_reach today                                                 | v1 bam_reach                              |
|-----------------------|-------------------------------------------------------------------|-------------------------------------------|
| `box_lattice`         | `sampling.Box.grid`, `placement.WorkBox.local_points`              | `rectangle_point_generator`               |
| `posed`               | `viewer.box_positions`, `placement.WorkBox.to_world`               | `table_point_generator` (+ pose_matrix)   |
| `surface_grid`        | `ready.Workspace.points`                                          | -                                         |
| `in_sphere` / `sphere_lattice` / `shell_lattice` | -                                      | `mask_sphere`, `sphere_point_generator`, `donut_point_generator` |
| `sphere_surface`      | -                                                                 | -  (graspnet `generate_views(N, center, R)`) |
| `fit_lattice`         | `sampling.fit_grid` (+ `fit_shapes`, `GridShape`)                  | the FK-bounded centred grid               |
| `voxel_keys`          | `sampling.voxel_keys`                                             | voxelise the FK cloud                     |

The FK cloud itself is NOT here: it calls an arm. `fit_lattice` takes the cloud's points, so "FK cloud -> fitted
shape -> lattice" is `fit_lattice(arm.forward(q)[0][:, :3, 3], step)` in the package that owns the arm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .orientations import fibonacci_directions

HULL_DIRECTIONS = 98  # planes of the convex-hull fit (a k-DOP: an outer approximation of the hull)
SHAPES = ("box", "sphere", "cylinder", "hull")


def box_lattice(size, step, center=(0.0, 0.0, 0.0)) -> np.ndarray:
    """(P, 3) centred lattice of a box. WHY expand, never shrink (v1, kept): each side grows to the next whole
    number of steps around a fixed centre, so an authored box is never clipped. A zero-size side is one layer."""
    step = np.broadcast_to(np.asarray(step, float), (3,))
    axes = []
    for middle, side, spacing in zip(center, size, step):
        n = int(np.ceil(side / spacing - 1e-9)) if side > 0 else 0
        half = n * spacing / 2
        axes.append(middle + np.linspace(-half, half, n + 1) if n else np.array([middle]))
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def posed(points, pose) -> np.ndarray:
    """(P, 3) local points, (4, 4) pose -> (P, 3) in the pose's parent frame."""
    pose = np.asarray(pose, float)
    return np.asarray(points, float) @ pose[:3, :3].T + pose[:3, 3]


def in_box(points, size, center=(0.0, 0.0, 0.0), pad: float = 1e-9) -> np.ndarray:
    """(P,) bool: inside an axis-aligned box (`pad` grows it)."""
    lower = np.asarray(center, float) - np.asarray(size, float) / 2 - pad
    upper = np.asarray(center, float) + np.asarray(size, float) / 2 + pad
    return np.all((points >= lower) & (points <= upper), axis=-1)


def surface_grid(length: float, width: float, per_side: int) -> np.ndarray:
    """(per_side**2, 3) points on a rectangle in its own frame (x along `length`, y across `width`, z = 0),
    corners included: `ready.Workspace.points` before it is posed."""
    fractions = np.linspace(-0.5, 0.5, per_side)
    along, across = np.meshgrid(fractions * length, fractions * width, indexing="ij")
    return np.stack([along.ravel(), across.ravel(), np.zeros(along.size)], axis=-1)


def in_sphere(points, diameter: float, center=(0.0, 0.0, 0.0), inside: bool = True) -> np.ndarray:
    """(P,) bool: inside (or, `inside=False`, outside) a sphere. v1's `mask_sphere(points, diameter, sign)`."""
    distance = np.linalg.norm(np.asarray(points, float) - np.asarray(center, float), axis=-1)
    return distance <= diameter / 2 if inside else distance > diameter / 2


def sphere_lattice(diameter: float, step: float, center=(0.0, 0.0, 0.0)) -> np.ndarray:
    """(P, 3) lattice points inside a ball."""
    lattice = box_lattice((diameter,) * 3, step, center)
    return lattice[in_sphere(lattice, diameter, center)]


def shell_lattice(inner_diameter: float, outer_diameter: float, step: float, center=(0.0, 0.0, 0.0)) -> np.ndarray:
    """(P, 3) lattice points between two spheres (v1's donut)."""
    lattice = box_lattice((outer_diameter,) * 3, step, center)
    keep = in_sphere(lattice, outer_diameter, center) & in_sphere(lattice, inner_diameter, center, inside=False)
    return lattice[keep]


def sphere_surface(n: int, radius: float = 1.0, center=(0.0, 0.0, 0.0), convention: str = "robot_reach") -> np.ndarray:
    """(n, 3) points evenly over a sphere's surface (graspnet's `generate_views(n, center=, R=)` with
    convention="graspnet")."""
    return radius * fibonacci_directions(n, convention) + np.asarray(center, float)


def voxel_keys(points, step: float, origin=None) -> np.ndarray:
    """(N, 3) integer voxel indices (nearest lattice node)."""
    origin = np.zeros(3) if origin is None else np.asarray(origin, float)
    return np.floor((np.asarray(points, float) - origin) / step + 0.5).astype(np.int64)


# ------------------------------------------------------------------------------------------ shapes around a cloud
@dataclass(frozen=True, eq=False)
class Shape:
    """A volume fitted around a cloud: box, sphere, cylinder (vertical axis) or hull (a k-DOP from outside).
    Plain numbers and arrays; `pad` already included."""

    kind: str
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius: float = 0.0
    z_range: tuple[float, float] = (0.0, 0.0)
    size: tuple[float, float, float] = (0.0, 0.0, 0.0)  # box
    normals: np.ndarray | None = None  # hull (K, 3)
    offsets: np.ndarray | None = None  # hull (K,)

    def contains(self, points, tol: float = 1e-9) -> np.ndarray:
        points = np.asarray(points, float).reshape(-1, 3)
        if self.kind == "box":
            return in_box(points, self.size, self.center, pad=tol)
        if self.kind == "sphere":
            return np.linalg.norm(points - np.asarray(self.center), axis=1) <= self.radius + tol
        if self.kind == "cylinder":
            rho = np.linalg.norm(points[:, :2] - np.asarray(self.center[:2]), axis=1)
            return (rho <= self.radius + tol) & (points[:, 2] >= self.z_range[0] - tol) & (points[:, 2] <= self.z_range[1] + tol)
        if self.kind == "hull":
            return np.all(points @ self.normals.T <= self.offsets + tol, axis=1)
        raise ValueError(f"unknown shape {self.kind!r}")


def bounding_box(points, flat_tol: float = 1e-6) -> tuple[tuple, tuple]:
    """(center, size) of the points' axis-aligned bounds; a flat axis (a planar arm) stays exactly 0."""
    lower, upper = points.min(0), points.max(0)
    size = upper - lower
    size = np.where(size < flat_tol, 0.0, size)
    return tuple((lower + upper) / 2), tuple(size)


def fit_shapes(points, pad: float) -> dict[str, Shape]:
    """Every candidate shape around `points`, each padded by `pad` (m)."""
    points = np.asarray(points, float).reshape(-1, 3)
    lower, upper = points.min(0), points.max(0)
    center, size = bounding_box(points)
    padded = tuple(side + 2 * pad if side > 0 else 0.0 for side in size)
    out = {"box": Shape("box", tuple(center), size=padded)}
    # sphere: the smallest of the bbox centre, the centroid and a Badoiu-Clarkson minimum-ball estimate
    centers = [(lower + upper) / 2, points.mean(0)]
    estimate = centers[0].copy()
    for k in range(1, 120):
        farthest = points[int(np.argmax(np.linalg.norm(points - estimate, axis=1)))]
        estimate = estimate + (farthest - estimate) / (k + 1)
    centers.append(estimate)
    best = min(centers, key=lambda c: float(np.max(np.linalg.norm(points - c, axis=1))))
    out["sphere"] = Shape("sphere", tuple(float(v) for v in best), radius=float(np.max(np.linalg.norm(points - best, axis=1))) + pad)
    middle_xy = (lower[:2] + upper[:2]) / 2
    rho = float(np.max(np.linalg.norm(points[:, :2] - middle_xy, axis=1)))
    out["cylinder"] = Shape("cylinder", (float(middle_xy[0]), float(middle_xy[1]), float((lower[2] + upper[2]) / 2)),
                            radius=rho + pad, z_range=(float(lower[2] - pad), float(upper[2] + pad)))
    normals = fibonacci_directions(HULL_DIRECTIONS)
    offsets = np.max(points @ normals.T, axis=0) + pad
    out["hull"] = Shape("hull", tuple(float(v) for v in (lower + upper) / 2), normals=normals, offsets=offsets)
    return out


def fit_lattice(points, step, pad: float | None = None, shapes=SHAPES) -> tuple[np.ndarray, Shape, dict[str, int]]:
    """The bounding-box lattice of `points`, kept inside the candidate shape with the fewest lattice points that
    still holds every point, padded by one step. Returns (positions (P, 3), the shape used, {shape: count}).
    `sampling.fit_grid` is this plus robot_reach's `GridShape` (golden numbers: tests/test_generators.py)."""
    points = np.asarray(points, float).reshape(-1, 3)
    pad = float(np.max(step)) if pad is None else float(pad)  # per-axis steps pad by the largest
    center, size = bounding_box(points)
    lattice = box_lattice(size, step, center)
    fits = fit_shapes(points, pad)
    counts, kept = {}, {}
    for name in shapes:
        shape = fits[name]
        if not np.all(shape.contains(points)):  # cannot happen by construction; never trade truth for points
            continue
        keep = lattice if name == "box" else lattice[shape.contains(lattice)]
        counts[name], kept[name] = len(keep), keep
    # WHY ties go to the earlier (simpler) shape: the box is v1's answer and is easiest to read.
    name = min(counts, key=lambda k: (counts[k], list(shapes).index(k)))
    return kept[name], fits[name], counts
