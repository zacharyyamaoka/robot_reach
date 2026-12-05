"""What a camera sees, at its real pixels: the arm, the work surface and its items, and which surface pixels the arm hides.

Zach, 2026-12-05 (the ready viewer): "render what the camera actually sees at the camera's real pixel resolution ... the rendered
image ... the per-pixel occlusion mask (belt pixels covered by the arm or not), with an opacity slider". The scoring keeps the coarse
angular z-buffer (`goals.occlusion_mask`, ~ms per pose for thousands of candidates); this is the picture of ONE pose, ~0.3-1 s.

How (numpy only, no GPU, no rendering library):

- The arm: every drawn mesh's triangles, posed per configuration by the arm's own `mesh_poses`, projected through the pinhole
  (`goals.Camera.frame` + `pinhole`) and rasterised into a z-buffer: triangles bucketed by their pixel box size, each bucket's
  candidate pixels tested by edge functions at once, depth linear in screen space (exact enough at these distances). Flat shading:
  Lambert of the face normal against the view ray, plus ambient.
- The surface: per pixel, the ray meets the workspace's plane analytically; inside its rectangle it is the belt.
- The items: boxes, rasterised like the arm.
- The mask: a belt pixel is hidden when the arm (not an item) is nearer the camera than the belt along that ray.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

BELT_RGB = (128, 136, 148)
ITEM_RGB = (226, 150, 60)
ARM_RGB = (180, 186, 196)
BACKGROUND_RGB = (24, 26, 30)
HIDDEN_RGB = (214, 40, 40)
SEEN_RGB = (46, 160, 90)


@dataclass(frozen=True, eq=False)
class CameraView:
    """One render: rgb (H, W, 3) uint8; mask (H, W) int8 (-1 not the work surface, 0 seen, 1 hidden by the arm); the pinhole used and
    whether it was assumed."""

    rgb: np.ndarray
    mask: np.ndarray
    pinhole: tuple
    assumed: bool

    @property
    def hidden_fraction(self) -> float:
        belt = self.mask >= 0
        return float((self.mask == 1).sum() / max(1, belt.sum()))

    def mask_rgb(self) -> np.ndarray:
        out = np.empty(self.mask.shape + (3,), np.uint8)
        out[:] = BACKGROUND_RGB
        out[self.mask == 0] = SEEN_RGB
        out[self.mask == 1] = HIDDEN_RGB
        return out

    def blend(self, alpha: float) -> np.ndarray:
        """The render with the mask laid over it at `alpha` (0 = the render, 1 = the mask) on the work surface's pixels."""
        a = float(np.clip(alpha, 0.0, 1.0))
        out = self.rgb.astype(np.float32)
        belt = self.mask >= 0
        out[belt] = (1 - a) * out[belt] + a * self.mask_rgb()[belt].astype(np.float32)
        return out.astype(np.uint8)


def _box_mesh(centre, axes, size) -> tuple[np.ndarray, np.ndarray]:
    """A box standing on the surface at `centre` (axes a, c, up; size l, w, h): (8, 3) vertices, (12, 3) faces."""
    a, c, up = (np.asarray(v, float) for v in axes)
    l, w, h = size
    V = np.array([np.asarray(centre) + sa * l / 2 * a + sc * w / 2 * c + z * h * up for z in (0, 1) for sa in (-1, 1) for sc in (-1, 1)])
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


class _Frame:
    """One image's buffers: depth (H*W), rgb (H*W, 3), arm depth (H*W)."""

    def __init__(self, W, H, fx, fy, cx, cy, c, R):
        self.W, self.H, self.fx, self.fy, self.cx, self.cy, self.c, self.R = W, H, fx, fy, cx, cy, c, R
        self.depth = np.full(H * W, np.inf)
        self.rgb = np.empty((H * W, 3), np.float32)
        self.rgb[:] = BACKGROUND_RGB
        self.arm_depth = np.full(H * W, np.inf)

    def raster(self, V: np.ndarray, F: np.ndarray, color, *, arm: bool, budget: int = 4_000_000):
        """Triangles V (n, 3) world, F (m, 3), one colour (3,) or per face (m, 3): into the z-buffer, flat shaded."""
        if not len(F):
            return
        d = (V - self.c) @ self.R
        z = d[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = self.fx * d[:, 0] / z + self.cx, self.fy * d[:, 1] / z + self.cy
        tri = F[np.all(z[F] > 1e-3, axis=1)]
        if not len(tri):
            return
        P = V[tri]  # (m, 3, 3)
        nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        view = self.c - P.mean(1)
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        lam = np.abs(np.einsum("ij,ij->i", nrm, view))
        col = np.broadcast_to(np.asarray(color, np.float32), (len(F), 3))[np.all(z[F] > 1e-3, axis=1)] if np.ndim(color) == 2 else \
            np.broadcast_to(np.asarray(color, np.float32), (len(tri), 3))
        col = col * (0.35 + 0.65 * lam)[:, None]
        U, Vv, Z = u[tri], v[tri], z[tri]
        x0 = np.floor(U.min(1)).astype(np.int64)
        x1 = np.ceil(U.max(1)).astype(np.int64)
        y0 = np.floor(Vv.min(1)).astype(np.int64)
        y1 = np.ceil(Vv.max(1)).astype(np.int64)
        on = (x1 >= 0) & (x0 < self.W) & (y1 >= 0) & (y0 < self.H)
        x0, y0 = np.clip(x0, 0, self.W - 1), np.clip(y0, 0, self.H - 1)
        x1, y1 = np.clip(x1, 0, self.W - 1), np.clip(y1, 0, self.H - 1)
        size = np.maximum(x1 - x0, y1 - y0) + 1
        bucket = np.ceil(np.log2(np.maximum(size, 1))).astype(int)
        big = on & (bucket > 5)
        for k in np.flatnonzero(big):  # WHY spans: a triangle a few hundred pixels wide would test its whole box (B² pixels) at once
            self._span(U[k], Vv[k], Z[k], col[k], (x0[k], x1[k], y0[k], y1[k]), arm)
        for b in np.unique(bucket[on & ~big]):
            B = 1 << int(b)
            idx_all = np.flatnonzero(on & ~big & (bucket == b))
            step = max(1, budget // (B * B))
            ox, oy = np.meshgrid(np.arange(B), np.arange(B))
            ox, oy = ox.ravel(), oy.ravel()
            for s0 in range(0, len(idx_all), step):
                k = idx_all[s0 : s0 + step]
                px = x0[k, None] + ox[None]
                py = y0[k, None] + oy[None]
                inb = (px <= x1[k, None]) & (py <= y1[k, None])
                fx_, fy_ = px + 0.5, py + 0.5
                ax, ay, bx, by, cx_, cy_ = U[k, 0, None], Vv[k, 0, None], U[k, 1, None], Vv[k, 1, None], U[k, 2, None], Vv[k, 2, None]
                area = (bx - ax) * (cy_ - ay) - (by - ay) * (cx_ - ax)
                w0 = (bx - fx_) * (cy_ - fy_) - (by - fy_) * (cx_ - fx_)
                w1 = (cx_ - fx_) * (ay - fy_) - (cy_ - fy_) * (ax - fx_)
                w2 = (ax - fx_) * (by - fy_) - (ay - fy_) * (bx - fx_)
                sgn = np.sign(area)
                inside = inb & (w0 * sgn >= 0) & (w1 * sgn >= 0) & (w2 * sgn >= 0) & (np.abs(area) > 1e-12)
                if not inside.any():
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    zz = (w0 * Z[k, 0, None] + w1 * Z[k, 1, None] + w2 * Z[k, 2, None]) / area
                rows, cols = np.nonzero(inside)
                pix = py[rows, cols] * self.W + px[rows, cols]
                zf = zz[rows, cols]
                np.minimum.at(self.depth, pix, zf)
                win = zf <= self.depth[pix] + 1e-9
                self.rgb[pix[win]] = col[k[rows[win]]]
                if arm:
                    np.minimum.at(self.arm_depth, pix, zf)


    def _span(self, U, V, Z, col, box, arm: bool):
        """One large triangle, row by row: each pixel row's x interval inside it, depth from its screen-space plane."""
        x0, x1, y0, y1 = (int(v) for v in box)
        ys = np.arange(y0, y1 + 1) + 0.5
        lo, hi = np.full(len(ys), np.inf), np.full(len(ys), -np.inf)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            ya, yb = V[i], V[j]
            if abs(yb - ya) < 1e-12:
                continue
            t = (ys - ya) / (yb - ya)
            ok = (t >= 0) & (t <= 1)
            x = U[i] + t * (U[j] - U[i])
            lo = np.where(ok, np.minimum(lo, x), lo)
            hi = np.where(ok, np.maximum(hi, x), hi)
        xs0 = np.clip(np.ceil(lo - 0.5), x0, x1).astype(np.int64)
        xs1 = np.clip(np.floor(hi - 0.5), x0, x1).astype(np.int64)
        n = np.where(np.isfinite(lo) & (xs1 >= xs0), xs1 - xs0 + 1, 0)
        if not n.sum():
            return
        row = np.repeat(np.arange(len(ys)), n)
        px = xs0[row] + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        py = y0 + row
        M = np.array([[U[0], V[0], 1.0], [U[1], V[1], 1.0], [U[2], V[2], 1.0]])
        try:
            a, b, c = np.linalg.solve(M, Z)
        except np.linalg.LinAlgError:
            return
        zf = a * (px + 0.5) + b * (py + 0.5) + c
        pix = py * self.W + px
        np.minimum.at(self.depth, pix, zf)
        win = zf <= self.depth[pix] + 1e-9
        self.rgb[pix[win]] = col
        if arm:
            np.minimum.at(self.arm_depth, pix, zf)


class CameraRenderer:
    """`render(camera, q, workspace, items)` -> CameraView for one arm (its drawn meshes; point-set meshes are left out)."""

    def __init__(self, arm):
        self.arm = arm
        self.parts = [(k, np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), np.asarray(m.color or ARM_RGB, np.float32))
                      for k, m in enumerate(arm.meshes) if m.draw and m.faces is not None and len(m.faces)]

    def render(self, camera, q, workspace=None, items=()) -> CameraView:
        """`items`: (centre on the surface (3,), size (l, w, h)) boxes in the workspace's axes (default: the workspace's own items)."""
        (W, H, fx, fy, cx, cy), assumed = camera.pinhole()
        c = np.asarray(camera.position, float)
        R = camera.frame(None if workspace is None else workspace.centre)  # columns: x right, y down, z forward
        f = _Frame(W, H, fx, fy, cx, cy, c, R)
        mask = np.full(H * W, -1, np.int8)
        belt_depth = np.full(H * W, np.inf)
        if workspace is not None:
            u, v = np.meshgrid(np.arange(W), np.arange(H))
            rays = np.stack([(u.ravel() + 0.5 - cx) / fx, (v.ravel() + 0.5 - cy) / fy, np.ones(H * W)], 1) @ R.T  # z-depth 1 along the axis
            n = workspace.up
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((np.asarray(workspace.centre) - c) @ n) / (rays @ n)
            hit = np.isfinite(t) & (t > 0)
            inside = hit & workspace.over(c + rays * np.where(hit, t, 0.0)[:, None])
            belt_depth[inside] = t[inside]
            f.depth[inside] = t[inside]
            shade = 0.55 + 0.45 * np.clip(-(rays[inside] / np.linalg.norm(rays[inside], axis=1, keepdims=True)) @ n, 0, 1)
            f.rgb[inside] = np.asarray(BELT_RGB, np.float32) * shade[:, None]
            mask[inside] = 0
            a_, c_ = workspace.axes
            boxes = list(items) if items else [(p, i.size) for p, i in zip(workspace.item_centres(), workspace.items)]
            for centre, size in boxes:
                Vb, Fb = _box_mesh(centre, (a_, c_, workspace.up), size)
                f.raster(Vb, Fb, ITEM_RGB, arm=False)
        T = np.asarray(self.arm.mesh_poses(np.asarray(q, float)[None]), float)[0]
        for k, Vm, Fm, col in self.parts:
            if np.all(np.isfinite(T[k])):
                f.raster(Vm @ T[k, :3, :3].T + T[k, :3, 3], Fm, col, arm=True)
        hidden = (mask >= 0) & (f.arm_depth < belt_depth - 1e-4)
        mask[hidden] = 1
        return CameraView(rgb=np.clip(f.rgb, 0, 255).astype(np.uint8).reshape(H, W, 3), mask=mask.reshape(H, W),
                          pinhole=(W, H, fx, fy, cx, cy), assumed=assumed)


def project(camera, points: np.ndarray) -> np.ndarray:
    """(P, 3) world -> (P, 2) pixel (u, v) through the camera's pinhole (NaN behind it)."""
    (W, H, fx, fy, cx, cy), _ = camera.pinhole()
    d = (np.asarray(points, float) - np.asarray(camera.position, float)) @ camera.frame()
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([fx * d[:, 0] / d[:, 2] + cx, fy * d[:, 1] / d[:, 2] + cy], 1)
    uv[d[:, 2] <= 0] = math.nan
    return uv


__all__ = ["CameraRenderer", "CameraView", "project"]
