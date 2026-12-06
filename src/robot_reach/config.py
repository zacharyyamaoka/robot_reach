"""`ReachConfig`: everything one reach analysis is computed with, as one frozen value.

    import robot_reach as reach

    config = reach.ReachConfig(
        step=(0.05, 0.05, 0.025),                     # voxel step per axis, m (one number = every axis)
        grid_shape="auto",                            # auto | box | sphere | cylinder | hull | your generator
        n_fk=20_000,                                  # FK samples that bound the grid
        joint_axes=((1, 2),), joint_cells=91,         # the joint maps
        orientation=reach.OrientationConfig(down=(0, 0, -1), tilt_step_deg=45, roll_step_deg=60, max_tilt_deg=180),
    )
    result = reach.analyze(arm, config)
    result.reach_config == config                     # recorded in result.json, read back by reach.load

It holds what the viewer's "Workspace > Computed with" card sets (voxel step, grid shape, orientation steps, angles up
to, the down direction) plus what analyze() took as keyword arguments (n_fk, joint maps, seed, floor, singularity).
The generators turn it into the analysis' inputs: `config.orientation.build()` is the `OrientationSet`, and
`points.grid_for_cloud` (generators.points.fit_lattice underneath) is the bubble's `PositionSet`.

WHY one payload (Zach, 2026-12-06): a result must record exactly how it was computed, and the viewer, the CLI and a
script must ask for the same analysis the same way. Thirteen keyword arguments recorded as a loose `config` dict could
not be replayed; this round-trips (`to_json` / `from_json`) and a v1-v3 result is upgraded to one on load
(`from_legacy`).

WHY `step` per axis: a belt is wide and flat; a 5 mm vertical step does not need a 5 mm step along it.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .orientations import DOWN, OrientationSet

GRID_SHAPES = ("auto", "box", "sphere", "cylinder", "hull")


def _xyz(value, what: str) -> tuple[float, float, float] | None:
    if value is None:
        return None
    arr = np.broadcast_to(np.asarray(value, float), (3,))
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(f"{what} must be positive and finite, got {value!r}")
    return tuple(float(v) for v in arr)


@dataclass(frozen=True)
class OrientationConfig:
    """The orientation set's recipe: rings every `tilt_step_deg` from `down` out to `max_tilt_deg`, a roll every
    `roll_step_deg` at each direction. Defaults: 22 directions x 6 rolls = 132 orientations."""

    down: tuple[float, float, float] = DOWN  # the direction that defines top-down and hemisphere
    tilt_step_deg: float = 45.0
    roll_step_deg: float = 60.0
    max_tilt_deg: float = 180.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "down", tuple(float(v) for v in np.asarray(self.down, float).reshape(3)))
        for name in ("tilt_step_deg", "roll_step_deg", "max_tilt_deg"):
            object.__setattr__(self, name, float(getattr(self, name)))

    @property
    def n_rolls(self) -> int:
        return max(1, int(round(360.0 / max(self.roll_step_deg, 1e-6))))

    def build(self) -> OrientationSet:
        """The `OrientationSet` (generators.orientations.tilt_rings x rolls, wrapped with its masks)."""
        return OrientationSet.sample(down=self.down, tilt_step_deg=max(self.tilt_step_deg, 1.0), n_rolls=self.n_rolls,
                                     max_tilt_deg=float(np.clip(self.max_tilt_deg, 0.0, 180.0)))

    @classmethod
    def from_set(cls, orientations: OrientationSet) -> OrientationConfig:
        """The recipe read back from a set (its `resolution()`): exact for a set `build()` made."""
        r = orientations.resolution()
        return cls(down=tuple(r["approach"]), tilt_step_deg=r["tilt_step_deg"] or 45.0,
                   roll_step_deg=r["roll_step_deg"] or 360.0, max_tilt_deg=r["tilt_max_deg"])


@dataclass(frozen=True)
class ReachConfig:
    """How a reach analysis is computed. Every field has the default `reach.analyze(arm)` uses."""

    step: tuple[float, float, float] | None = None  # voxel step per axis, m; None = longest FK side / steps_across
    steps_across: int | None = None  # grid steps along the FK cloud's longest side when `step` is None (18 3-D, 40 planar)
    # "auto" (tightest of box / sphere / cylinder / hull), one of those, or a generator (cloud (N, 3), step (3,)) -> (P, 3)
    grid_shape: str | Callable = "auto"
    box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None  # (center, size): an authored box
    n_fk: int = 20_000
    seed: int = 0
    joint_axes: tuple[tuple[int, ...], ...] | None = None  # None = analyze.default_joint_axes(arm)
    joint_cells: int = 91  # cells per axis of a joint-map sweep
    orientation: OrientationConfig = field(default_factory=OrientationConfig)
    floor_z: float | None = None  # a convenience floor plane for toy arms
    singular_tol: float = 0.01

    def __post_init__(self) -> None:
        object.__setattr__(self, "step", _xyz(self.step, "ReachConfig.step"))
        if isinstance(self.grid_shape, str) and self.grid_shape not in GRID_SHAPES:
            raise ValueError(f"grid_shape {self.grid_shape!r}: one of {GRID_SHAPES}, or a generator function")
        if self.box is not None:
            box = self.box
            if hasattr(box, "center"):  # a reach.Box
                box = (box.center, box.size)
            center, size = box
            object.__setattr__(self, "box", (tuple(float(v) for v in center), tuple(float(v) for v in size)))
        if self.joint_axes is not None:
            object.__setattr__(self, "joint_axes", tuple(tuple(int(a) for a in axes) for axes in self.joint_axes))
        if isinstance(self.orientation, dict):
            object.__setattr__(self, "orientation", OrientationConfig(**self.orientation))
        object.__setattr__(self, "n_fk", int(self.n_fk))
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "joint_cells", int(self.joint_cells))
        object.__setattr__(self, "singular_tol", float(self.singular_tol))

    def replace(self, **changes) -> ReachConfig:
        """A copy with these fields changed (`orientation` may be a dict of its fields)."""
        if isinstance(changes.get("orientation"), dict):
            changes["orientation"] = replace(self.orientation, **changes["orientation"])
        return replace(self, **changes)

    @property
    def custom_grid(self) -> bool:
        return callable(self.grid_shape)

    # ------------------------------------------------------------------ JSON (result.json "reach_config")
    def to_json(self) -> dict:
        out = asdict(replace(self, grid_shape="auto"))
        out["grid_shape"] = _callable_name(self.grid_shape) if callable(self.grid_shape) else self.grid_shape
        out["step"] = None if self.step is None else list(self.step)
        out["box"] = None if self.box is None else {"center": list(self.box[0]), "size": list(self.box[1])}
        out["joint_axes"] = None if self.joint_axes is None else [list(a) for a in self.joint_axes]
        out["orientation"]["down"] = list(self.orientation.down)
        return out

    @classmethod
    def from_json(cls, doc: dict) -> ReachConfig:
        """Inverse of `to_json`. A generator is re-imported by its `module:qualname`; one that cannot be (a local
        function, a renamed module) comes back as that string, which records how the result was made but cannot run."""
        doc = dict(doc)
        shape = doc.get("grid_shape", "auto")
        if isinstance(shape, str) and shape not in GRID_SHAPES:
            doc["grid_shape"] = _import_callable(shape)
        if isinstance(doc["grid_shape"], str) and doc["grid_shape"] not in GRID_SHAPES:
            return cls._unrunnable(doc)
        box = doc.get("box")
        doc["box"] = None if box is None else (tuple(box["center"]), tuple(box["size"]))
        doc["orientation"] = OrientationConfig(**doc.get("orientation", {}))
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in doc.items() if k in known})

    @classmethod
    def _unrunnable(cls, doc: dict) -> ReachConfig:
        made = cls.from_json({**doc, "grid_shape": "auto"})
        object.__setattr__(made, "grid_shape", doc["grid_shape"])  # the generator's name, kept as provenance
        return made

    @classmethod
    def from_legacy(cls, config: dict, joint_maps: list[dict] | None = None) -> ReachConfig:
        """The upgrade path for a result saved before ReachConfig (result.v1-v3): rebuilt from its `config` dict and
        its `config["settings"]`. What those never recorded takes today's default (`joint_cells`, an authored box)."""
        settings = config.get("settings") or {}
        orient = settings.get("orientation") or {}
        step = config.get("step") or settings.get("step_m")
        shape = "auto" if settings.get("grid_shape_auto", False) else settings.get("grid_shape", "box")
        axes = None
        if joint_maps:
            axes = tuple(dict.fromkeys(tuple(int(a) for a in m["axes"]) for m in joint_maps))
        orientation = OrientationConfig()
        if orient:
            orientation = OrientationConfig(down=tuple(orient.get("approach", DOWN)), tilt_step_deg=orient.get("tilt_step_deg") or 45.0,
                                            roll_step_deg=orient.get("roll_step_deg") or 360.0,
                                            max_tilt_deg=orient.get("tilt_max_deg", 180.0))
        return cls(step=step, grid_shape=shape if shape in GRID_SHAPES else "box", n_fk=config.get("n_fk", 20_000),
                   seed=config.get("seed", 0), joint_axes=axes, orientation=orientation, floor_z=config.get("floor_z"),
                   singular_tol=config.get("singular_tol", 0.01))


def _callable_name(fn) -> str:
    return f"{getattr(fn, '__module__', '?')}:{getattr(fn, '__qualname__', repr(fn))}"


def _import_callable(name: str):
    module, _, qualname = name.partition(":")
    try:
        obj = importlib.import_module(module)
        for part in qualname.split("."):
            obj = getattr(obj, part)
    except Exception:
        return name
    return obj if callable(obj) else name


__all__ = ["GRID_SHAPES", "OrientationConfig", "ReachConfig"]
