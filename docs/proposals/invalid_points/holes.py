"""Holes: unreachable grid points that the reachable ones enclose, by flood fill from outside the grid.

    from holes import find_holes
    h = find_holes(reach.positions, step, reach.workspace("reachable"))
    h.void        # (P,) bool: enclosed in 3-D (no 6-connected path of unreachable cells to outside the grid)
    h.slice_hole  # (P,) bool: enclosed within its own horizontal layer (z = const; planar arms: their plane)

WHY two definitions (measured 2026-12-06 on the UR5e): the UR's unreachable column around its base axis
(the wrist cannot get within d4 of it) is a hole in every horizontal layer, yet it opens to the outside at
the top and bottom, so a 3-D flood fill calls it "outside". A belt or a table is a layer; per-layer holes
are what bite a pick cell. 3-D voids are the floating ones (an obstacle in mid-air).

Pure numpy + scipy.ndimage.label: the same lattice `blobs.lattice_index` uses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

SIX = ndimage.generate_binary_structure(3, 1)
FOUR = ndimage.generate_binary_structure(2, 1)


@dataclass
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


def lattice(positions: np.ndarray, step: float) -> tuple[np.ndarray, tuple[int, int, int]]:
    ijk = np.round((positions - positions.min(0)) / step).astype(np.int64)
    return ijk, tuple(int(v) + 1 for v in ijk.max(0))


def find_holes(positions: np.ndarray, step: float, inside: np.ndarray, layer_axis: int | None = None) -> Holes:
    """`inside` (P,) bool = the workspace whose holes you want (reachable, top-down, ...). Grid cells never sampled
    count as outside. `layer_axis`: 2 (z) by default; a planar arm's flat axis is detected and its plane used."""
    ijk, shape = lattice(positions, step)
    pad = np.array(shape) + 2
    occ = np.zeros(pad, bool)
    occ[tuple((ijk + 1).T)] = inside
    # 3-D: the empty component(s) touching the padding are outside; every other empty sampled cell is a void
    lab, _ = ndimage.label(~occ, structure=SIX)
    outside = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                        lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    void_lab = np.where(np.isin(lab, outside), 0, lab)
    void_label = void_lab[tuple((ijk + 1).T)]
    void_label[inside] = 0
    # per layer (2-D, 4-connected): planar arms collapse one axis to a single layer
    flat = [a for a in range(3) if shape[a] == 1]
    axis = flat[0] if flat else (2 if layer_axis is None else layer_axis)
    slice_label = np.zeros(len(positions), np.int64)
    next_id = 1
    for k in range(1, pad[axis] - 1):
        sl = [slice(None)] * 3
        sl[axis] = k
        layer = occ[tuple(sl)]
        if not layer.any():
            continue
        lab2, n = ndimage.label(~layer, structure=FOUR)
        edge = np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]]))
        hole2 = np.where(np.isin(lab2, edge), 0, lab2)
        here = np.nonzero(ijk[:, axis] + 1 == k)[0]
        other = [a for a in range(3) if a != axis]
        ids = hole2[ijk[here, other[0]] + 1, ijk[here, other[1]] + 1]
        ids[inside[here]] = 0
        uniq = np.unique(ids[ids > 0])
        remap = {u: next_id + i for i, u in enumerate(uniq)}
        next_id += len(uniq)
        slice_label[here] = [remap.get(int(v), 0) for v in ids]
    return Holes(void_label > 0, void_label, slice_label > 0, slice_label, axis)
