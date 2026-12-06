"""Holes: unreachable grid points that the reachable ones enclose, found by flood fill from outside the grid.

    from robot_reach.holes import find_holes
    h = find_holes(reach.positions, step, reach.workspace("reachable"))
    h.void        # (P,) bool: enclosed in 3-D (no 6-connected path of empty cells to outside the grid)
    h.slice_hole  # (P,) bool: enclosed within its own horizontal layer (z = const; a planar arm: its plane)

WHY two definitions (docs/proposals/invalid_points, proposal 2, measured 2026-12-06 on the UR5e): the UR's unreachable
column round its base axis is a hole in every horizontal layer, yet it opens to the outside at the top and bottom, so a
3-D flood fill calls it "outside". A belt or a table is a layer, so per-layer holes are the ones that bite a pick cell;
3-D voids are the floating ones.

Pure numpy (the proposal used scipy.ndimage.label; the runtime stays numpy + robot_msgs): `label` is min-label
propagation with pointer jumping, fast for the few-ten-thousand-cell grids a reach map has.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Holes:
    void: np.ndarray  # (P,) bool
    void_label: np.ndarray  # (P,) int: which 3-D void (0 = none)
    slice_hole: np.ndarray  # (P,) bool
    slice_label: np.ndarray  # (P,) int: which hole, unique across layers (0 = none)
    layer_axis: int

    @property
    def n_voids(self) -> int:
        return int(len(np.unique(self.void_label[self.void_label > 0])))

    @property
    def n_slice_holes(self) -> int:
        return int(len(np.unique(self.slice_label[self.slice_label > 0])))


def label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Connected components of a bool array, face-connected (4 in 2-D, 6 in 3-D): (labels 1..n, 0 outside, n)."""
    mask = np.asarray(mask, bool)
    flat = mask.ravel()
    root = np.where(flat, np.arange(flat.size), flat.size)  # each cell points at the smallest index it is joined to
    big = flat.size
    lab = root.reshape(mask.shape)
    while True:
        new = lab.copy()
        for axis in range(mask.ndim):
            for shift in (1, -1):
                rolled = np.roll(lab, shift, axis=axis)
                edge = [slice(None)] * mask.ndim
                edge[axis] = 0 if shift == 1 else -1
                rolled[tuple(edge)] = big  # no wrap-around
                np.minimum(new, np.where(mask, rolled, big), out=new)
        new = np.where(mask, new, big)
        f = new.ravel()
        inside = f < big
        f[inside] = np.minimum(f[inside], f[f[inside]])  # pointer jump: adopt the root's root
        if np.array_equal(new, lab):
            break
        lab = new
    roots = lab.ravel()[flat]
    uniq, inv = np.unique(roots, return_inverse=True)
    out = np.zeros(flat.size, np.int64)
    out[flat] = inv + 1
    return out.reshape(mask.shape), len(uniq)


def lattice(positions: np.ndarray, step) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Integer lattice indices of grid points (per-axis step allowed)."""
    positions = np.asarray(positions, float)
    step = np.broadcast_to(np.asarray(step, float), (3,))
    ijk = np.round((positions - positions.min(0)) / step).astype(np.int64)
    return ijk, tuple(int(v) + 1 for v in ijk.max(0))


def _border_labels(lab: np.ndarray) -> np.ndarray:
    faces = []
    for axis in range(lab.ndim):
        faces += [np.take(lab, 0, axis=axis).ravel(), np.take(lab, -1, axis=axis).ravel()]
    return np.unique(np.concatenate(faces))


def find_holes(positions: np.ndarray, step, inside: np.ndarray, layer_axis: int | None = None) -> Holes:
    """`inside` (P,) bool = the workspace whose holes you want (reachable, top-down, ...). Lattice cells never sampled
    count as outside. `layer_axis`: 2 (z) by default; a planar arm's flat axis is detected and its plane used."""
    positions = np.asarray(positions, float)
    inside = np.asarray(inside, bool)
    if not len(positions):
        z = np.zeros(0, bool)
        return Holes(z, np.zeros(0, np.int64), z, np.zeros(0, np.int64), 2)
    ijk, shape = lattice(positions, step)
    pad = np.array(shape) + 2
    occ = np.zeros(pad, bool)
    occ[tuple((ijk + 1).T)] = inside
    lab, _ = label(~occ)
    void_lab = np.where(np.isin(lab, _border_labels(lab)), 0, lab)
    void_label = void_lab[tuple((ijk + 1).T)]
    void_label[inside] = 0
    _, void_label = np.unique(void_label, return_inverse=True)  # renumber 1..n (0 stays 0: it is the smallest)
    flat_axes = [a for a in range(3) if shape[a] == 1]
    axis = flat_axes[0] if flat_axes else (2 if layer_axis is None else layer_axis)
    other = [a for a in range(3) if a != axis]
    slice_label = np.zeros(len(positions), np.int64)
    next_id = 1
    for k in range(1, pad[axis] - 1):
        layer = np.take(occ, k, axis=axis)
        if not layer.any():
            continue
        lab2, _ = label(~layer)
        hole2 = np.where(np.isin(lab2, _border_labels(lab2)), 0, lab2)
        here = np.nonzero(ijk[:, axis] + 1 == k)[0]
        ids = hole2[ijk[here, other[0]] + 1, ijk[here, other[1]] + 1]
        ids[inside[here]] = 0
        uniq = np.unique(ids[ids > 0])
        remap = {int(u): next_id + i for i, u in enumerate(uniq)}
        next_id += len(uniq)
        slice_label[here] = [remap.get(int(v), 0) for v in ids]
    return Holes(void_label > 0, void_label.astype(np.int64), slice_label > 0, slice_label, axis)


__all__ = ["Holes", "find_holes", "label", "lattice"]
