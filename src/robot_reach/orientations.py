"""One shared orientation set, from which every workspace kind is a mask.

WHY one set crossed with every position (kept from bam_reach v1, FR "One orientation set is shared
across every position" and "One dexterous reach map derives workspace masks"): every point gets the
same orientation challenge, so scores compare across points, and the four workspace kinds come from
one IK run instead of four.

Directions are rings of constant angle from the approach axis (0 deg = straight along it), each
crossed with evenly spaced rolls about the tool axis. The ring at 0 deg is exactly the approach, so
"4-DOF" (approach fixed, yaw free) is an exact subset, never a nearest-neighbour guess.

**The down direction lives on the set** (Zach, 2026-12-06): `down` (stored as `approach`, the name saved files use)
defines top-down (the orientations along it, every roll) and hemisphere (within 90° of it). Those masks are computed
ONCE, when the set is made (`masks`), and every level, score and region reads them. Typically `down` is one of the
set's own orientations; when it is not, top-down is "not tested" (an empty mask), never promoted.

A different orientation set is a different analysis: `reach.analyze(arm, orientations=...)`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .generators import frames as _frames
from .generators import orientations as _orientations

# The named subsets a workspace level reads (P5, docs/proposals/api-layout-2026-12-06.md). An EMPTY subset means
# "not tested": the set holds no orientation of that kind, so no point can be judged on it.
SUBSETS = ("top_down", "hemisphere", "dexterous")
TOP_DOWN_TOL = 1e-6  # rad: "straight down" means the approach itself, not the nearest sampled direction


def default_subsets(tilt: np.ndarray) -> dict[str, np.ndarray]:
    """The subsets from the tilt alone: top-down = tilt 0 (every roll of the approach itself), hemisphere = tilt
    up to 90°, dexterous = all. A set with no tilt-0 orientation (a Fibonacci set) gets an EMPTY top-down subset."""
    tilt = np.asarray(tilt, float)
    return {"top_down": tilt < TOP_DOWN_TOL, "hemisphere": tilt <= np.pi / 2 + 1e-6, "dexterous": np.ones(len(tilt), bool)}


@dataclass(frozen=True, eq=False)
class OrientationSet:
    R: np.ndarray  # (O, 3, 3) base->tool rotations; column 2 is the approach axis
    tilt: np.ndarray  # (O,) angle between the tool +Z and the approach axis, rad
    roll: np.ndarray  # (O,) roll about the tool axis, rad
    approach: np.ndarray  # (3,) the reference approach direction (default straight down)
    # {"top_down", "hemisphere", "dexterous"} -> (O,) bool; None = `default_subsets(tilt)`. An empty one = not tested.
    subsets: Mapping[str, np.ndarray] | None = None
    _masks: dict = field(init=False, repr=False, compare=False)  # every subset, resolved once in __post_init__

    def __post_init__(self) -> None:
        n = len(np.asarray(self.R).reshape(-1, 3, 3))
        resolved = default_subsets(np.asarray(self.tilt, float).reshape(n))
        if self.subsets is not None:
            unknown = set(self.subsets) - set(SUBSETS)
            if unknown:
                raise ValueError(f"unknown orientation subsets {sorted(unknown)}: one of {SUBSETS}")
            resolved.update({name: np.asarray(mask, bool).reshape(n) for name, mask in self.subsets.items()})
        masks = {}
        for name in SUBSETS:
            mask = np.array(resolved[name], bool)
            mask.flags.writeable = False
            masks[name] = mask
        object.__setattr__(self, "_masks", masks)

    def __len__(self) -> int:
        return len(self.R)

    @property
    def down(self) -> np.ndarray:
        """(3,) the direction that defines top-down and hemisphere (the tool's +Z pointing along it = straight down).
        Saved and constructed as `approach`; `down` is its name in the contract."""
        return np.asarray(self.approach, float)

    @property
    def masks(self) -> dict[str, np.ndarray]:
        """{"top_down", "hemisphere", "dexterous"} -> (O,) read-only bool masks, computed once for this set."""
        return self._masks

    def subset(self, name: str) -> np.ndarray:
        """(O,) bool: the orientations of a named subset (`SUBSETS`; "four_dof" is top_down's old name)."""
        name = "top_down" if name == "four_dof" else name
        if name not in SUBSETS:
            raise ValueError(f"unknown orientation subset {name!r}: one of {SUBSETS}")
        return self._masks[name]

    def tested(self, name: str) -> bool:
        """Does the set hold any orientation of this subset? False = levels built on it are "not tested"."""
        return bool(self.subset(name).any())

    @property
    def top_down(self) -> np.ndarray:
        """Approach fixed, every roll: the top-down picking set (empty = top-down not tested)."""
        return self.subset("top_down")

    @property
    def four_dof(self) -> np.ndarray:
        """`top_down`'s old name, kept: the map's masks and saved callers say four_dof."""
        return self.subset("top_down")

    @property
    def hemisphere(self) -> np.ndarray:
        """Every approach within 90 deg of the reference, every roll."""
        return self.subset("hemisphere")

    @property
    def dexterous(self) -> np.ndarray:
        return self.subset("dexterous")

    @classmethod
    def from_rotations(cls, rotations, approach=None, *, down=None, subsets: Mapping[str, np.ndarray] | None = None) -> OrientationSet:
        """ANY generator's rotations (O, 3, 3), tool approach in column 2, as a set the engine can level.

        Tilt and roll are read back from the rotations (`generators.orientations.tilt_and_roll`). The subsets default
        to `default_subsets(tilt)`, so a set with no orientation exactly along `approach` (a Fibonacci set, graspnet's
        views) has an EMPTY top-down subset: `ReachMap.levels()` then says top-down is not tested instead of promoting
        hemisphere points to it. Pass `subsets` to name your own (an empty mask still means "not tested").

        WHY (P5, docs/proposals/api-layout-2026-12-06.md): the spike fed graspnet's 64 Fibonacci views through the
        engine and `levels()` called 115 of 117 belt points top-down with zero top-down orientations tested."""
        rotations = np.asarray(rotations, float).reshape(-1, 3, 3)
        approach = _frames.unit(np.asarray(_down_of(approach, down), float))
        tilt, roll = _orientations.tilt_and_roll(rotations, approach)
        tilt = np.where(tilt < 1e-9, 0.0, tilt)
        if subsets is not None:
            subsets = {name: np.asarray(mask, bool).reshape(len(rotations)) for name, mask in subsets.items()}
        return cls(R=rotations, tilt=tilt, roll=roll, approach=approach, subsets=subsets)

    @classmethod
    def sample(
        cls,
        approach=None,
        tilt_step_deg: float = 45.0,
        n_rolls: int = 6,
        max_tilt_deg: float = 180.0,
        *,
        down=None,
    ) -> OrientationSet:
        """Rings every `tilt_step_deg` from the approach out to `max_tilt_deg`, `n_rolls` rolls each.

        Defaults give 22 directions x 6 rolls = 132 orientations (4-DOF: 6, hemisphere: 90). The generators are
        `generators.orientations.tilt_rings` x `rolls` through `generators.frames.frames_from_axis`; ring 0 is
        exactly the approach, so the top-down rolls are rolls of one known frame."""
        a = _frames.unit(np.asarray(_down_of(approach, down), float))
        rings = _orientations.tilt_rings(a, tilt_step_deg, max_tilt_deg)
        rolls = _orientations.rolls(n_rolls)
        return cls(
            R=_frames.frames_from_axis(rings.directions, rolls),
            tilt=np.repeat(rings.tilt, n_rolls),
            roll=np.tile(rolls, len(rings.directions)),
            approach=a,
        )

    def resolution(self) -> dict:
        """The angular resolution of this set, read back from the set itself (so it is true for a
        loaded map too): tilt rings, roll steps and counts, in degrees.

        WHY (Zach, 2026-11-23: "its important though to basically set what you angular resolution is
        for this ... rotation range, and tilt range ... and then you set the step angle"): every
        "N / M orientations" in the viewer needs its denominator explained."""
        tilts = np.unique(np.round(np.rad2deg(self.tilt), 6))
        rolls = np.unique(np.round(np.rad2deg(self.roll), 6))
        n_rolls = len(rolls)
        return {
            "approach": tuple(float(v) for v in self.approach),
            "tilt_max_deg": float(tilts.max()) if len(tilts) else 0.0,
            "tilt_step_deg": float(np.min(np.diff(tilts))) if len(tilts) > 1 else 0.0,
            "n_tilt_rings": int(len(tilts)),
            "n_directions": int(len(self) // max(n_rolls, 1)),
            "roll_step_deg": float(360.0 / n_rolls) if n_rolls > 1 else 0.0,
            "roll_max_deg": float(rolls.max()) if len(rolls) else 0.0,
            "n_rolls": int(n_rolls),
            "n_orientations": int(len(self)),
        }

    def describe(self) -> str:
        """One line: ``approach -z: tilt 0…180° in 45° rings (22 directions) × roll 0…300° every 60°
        (6 rolls) = 132 orientations``."""
        r = self.resolution()
        a = np.asarray(r["approach"])
        axis = next((f"{'+-'[int(a[i] < 0)]}{'xyz'[i]}" for i in range(3) if abs(abs(a[i]) - 1) < 1e-9), f"({a[0]:+.2f}, {a[1]:+.2f}, {a[2]:+.2f})")
        tilt = (f"tilt 0…{r['tilt_max_deg']:.0f}° from it in {r['tilt_step_deg']:.0f}° rings" if r["n_tilt_rings"] > 1 else "tilt 0° only")
        roll = (f"roll 0…{r['roll_max_deg']:.0f}° every {r['roll_step_deg']:.0f}°" if r["n_rolls"] > 1 else "one roll")
        return (f"approach {axis}: {tilt} ({r['n_directions']} directions) × {roll} ({r['n_rolls']} rolls) "
                f"= {r['n_orientations']} orientations")

    def to_json(self) -> dict:
        """What result.json records about the set (the arrays live in the .npz): down, size, resolution, subset sizes."""
        return {"down": [float(v) for v in self.down], "n_orientations": len(self), "resolution": self.resolution(),
                "subset_sizes": {name: int(mask.sum()) for name, mask in self.masks.items()}}

    @classmethod
    def identity(cls) -> OrientationSet:
        """Position-only arms: one placeholder orientation that is never scored."""
        return cls(R=np.eye(3)[None], tilt=np.zeros(1), roll=np.zeros(1), approach=np.array([0.0, 0.0, -1.0]))


DOWN = (0.0, 0.0, -1.0)


def _down_of(approach, down):
    """`down=` (the contract's name) or `approach=` (the saved name, kept): one of them, default straight down."""
    if approach is not None and down is not None and not np.allclose(np.asarray(approach, float), np.asarray(down, float)):
        raise ValueError(f"approach={approach} and down={down} disagree: they are the same direction, pass one")
    value = down if down is not None else approach
    return DOWN if value is None else value
