"""The viewer's state logic, without viser: what the two steppers walk, the config the Points panel builds, and where
a posture sits on a joint-map picture. tests/test_viewer.py tests it directly; viewer.py only draws it.

    answers = PointAnswers(reach, p)                     # every stored answer at one grid point (no IK run)
    walk = answers.orientation_walk(answers.key_of(a))   # "Step orientation": same IK configuration, every orientation
    at_o = answers.answers_at(o)                         # "Step IK solution": same orientation, every IK solution, failed too

WHY two steppers (Zach, 2026-12-06 feedback on the reach viewer): one slider over every (orientation, IK solution) mixed
two questions. "Step orientation" keeps the IK configuration and walks the orientations it works for; "Step IK
solution" keeps the orientation and walks every solution there, the invalid ones with their reason. Reasons come from
the stored (position, orientation, IK solution) codes: "you have already done all of this", so nothing is re-solved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .codes import Code
from .config import GRID_SHAPES, OrientationConfig, ReachConfig
from .failures import CLOSEST_FIRST

# --------------------------------------------------------------------------------------------- steppers


@dataclass(frozen=True)
class Answer:
    """One stored IK answer at a grid point: orientation o, solver slot, its code, its joints (OK ones only: a reach map
    stores no joints for a rejected answer) and its IK configuration (OK ones on an arm that names them)."""

    o: int
    slot: int
    code: int
    q: np.ndarray | None = None
    config: int | None = None

    @property
    def ok(self) -> bool:
        return self.code == Code.OK


class PointAnswers:
    """Every non-PAD answer a reach map stored at grid point p, read from `code` (P, O, S) and `sol_index`/`sol_q`."""

    def __init__(self, reach, p: int):
        self.reach = reach
        self.p = int(p)
        self.code = np.asarray(reach.code[self.p])  # (O, S)
        sols = reach.solutions(self.p)
        configs = reach.solution_configs(self.p)
        self._ok = {}
        for i, (o, b, q) in enumerate(sols):
            self._ok[(o, b)] = (q, None if configs is None else int(configs[i]))
        tilt = np.asarray(reach.orientations.tilt, float)
        # straight down first, then outward ring by ring (the orientation set's own order within a ring)
        self.order = sorted(range(reach.n_orientations), key=lambda o: (round(float(tilt[o]), 9), o))

    # ---------------------------------------------------------------- one orientation: the IK-solution stepper
    def answers_at(self, o: int) -> list[Answer]:
        """Every IK answer at orientation o: working ones first, then the failed ones (closest to working first), each
        with its stored code. PAD slots (unused / duplicates) are not answers."""
        out = []
        for b, c in enumerate(self.code[o]):
            c = int(c)
            if c == Code.PAD:
                continue
            q, cfg = self._ok.get((o, b), (None, None))
            out.append(Answer(int(o), b, c, q, cfg))
        rank = {int(c): i for i, c in enumerate(CLOSEST_FIRST)}
        return sorted(out, key=lambda a: (not a.ok, rank.get(a.code, len(rank)), a.slot))

    # ---------------------------------------------------------------- one IK configuration: the orientation stepper
    def key_of(self, a: Answer) -> tuple[str, int]:
        """What "the same IK solution" means across orientations: its IK configuration when the arm names them (UR:
        shoulder x elbow x wrist), else the solver slot."""
        return ("config", a.config) if a.config is not None else ("slot", a.slot)

    def works(self, key: tuple[str, int], o: int) -> Answer | None:
        """The working answer of this IK configuration (or slot) at orientation o, if any."""
        kind, value = key
        for (oo, b), (q, cfg) in self._ok.items():
            if oo != o:
                continue
            if (kind == "config" and cfg == value) or (kind == "slot" and b == value):
                return Answer(o, b, int(Code.OK), q, cfg)
        return None

    def orientation_walk(self, key: tuple[str, int] | None) -> list[int]:
        """The orientations "Step orientation" walks: those this IK configuration works at, straight down first. When it
        works nowhere (a failed answer, an unreachable point), every orientation of the point."""
        if key is not None:
            walk = [o for o in self.order if self.works(key, o) is not None]
            if walk:
                return walk
        return list(self.order)

    def first(self) -> tuple[int, int]:
        """(orientation, index into answers_at) to show first: the straightest-down orientation with a working answer;
        an unreachable point: straight down, its closest-to-working failure."""
        for o in self.order:
            if any((o, b) in self._ok for b in range(self.code.shape[1])):
                return o, 0
        return self.order[0], 0

    @property
    def n_working_orientations(self) -> int:
        return len({o for o, _b in self._ok})


def step_index(i: int, n: int, d: int) -> int:
    """Prev / Next with wrap-around, on a 0-based index."""
    return 0 if n <= 0 else int((i + d) % n)


def step_label(i: int, n: int) -> str:
    """``"3/16"`` (1-based, as a person counts)."""
    return f"{i + 1}/{n}" if n else "0/0"


def closest_working(q: np.ndarray, code: np.ndarray, q_now) -> int | None:
    """Index of the working IK solution (code OK) nearest to the current joints (the jog's tool dragger keeps the arm
    on its branch); None when no solution works. Distance: largest joint move (rad), ties to the lower slot."""
    q, code = np.asarray(q, float), np.asarray(code)
    ok = np.nonzero(code == Code.OK)[0]
    if not len(ok):
        return None
    if q_now is None:
        return int(ok[0])
    d = np.max(np.abs(q[ok] - np.asarray(q_now, float)[None]), axis=1)
    return int(ok[int(np.argmin(d))])


# --------------------------------------------------------------------------------------------- the Points panel

GENERATORS = ("auto (fewest points)", "box", "sphere", "cylinder", "hull", "your box")


@dataclass(frozen=True)
class PointsFields:
    """The Points panel's fields, in the units a person types (mm, degrees). `to_config` is the `ReachConfig` they
    ask for; `from_config` reads one back. WHY a value, not widget reads: the panel IS the config payload, so the two
    must round-trip exactly (tests/test_viewer.py)."""

    generator: str = GENERATORS[0]
    step_mm: tuple[float, float, float] = (50.0, 50.0, 50.0)
    box_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    box_size: tuple[float, float, float] = (0.5, 0.5, 0.5)
    down: tuple[float, float, float] = (0.0, 0.0, -1.0)
    tilt_step_deg: float = 45.0
    roll_step_deg: float = 60.0
    max_tilt_deg: float = 180.0

    def to_config(self, base: ReachConfig | None = None) -> ReachConfig:
        """The config these fields ask for; what the panel does not show (n_fk, seed, joint maps, floor, singular
        tolerance) is kept from `base` (the result's own config)."""
        base = base or ReachConfig()
        down = np.asarray(self.down, float)
        if not np.all(np.isfinite(down)) or np.linalg.norm(down) < 1e-9:
            raise ValueError("the down direction needs a non-zero vector")
        down = down / np.linalg.norm(down)
        shape = "auto" if self.generator.startswith("auto") else self.generator
        box = None
        if shape == "your box":
            shape = "box"
            box = (tuple(float(v) for v in self.box_center), tuple(float(v) for v in self.box_size))
        return base.replace(step=tuple(max(float(v), 0.5) / 1000.0 for v in self.step_mm), steps_across=None, grid_shape=shape,
                            box=box, orientation=OrientationConfig(down=tuple(float(v) for v in down), tilt_step_deg=float(self.tilt_step_deg),
                                                                   roll_step_deg=float(self.roll_step_deg),
                                                                   max_tilt_deg=float(self.max_tilt_deg)))

    @classmethod
    def from_config(cls, config: ReachConfig, *, step_m=None) -> PointsFields:
        """The fields that show `config`. `step_m` (the step the result actually used) fills a config whose step was
        None (derived from steps_across)."""
        step = config.step or (tuple(np.broadcast_to(np.asarray(step_m, float), (3,))) if step_m is not None else (0.05, 0.05, 0.05))
        shape = config.grid_shape if isinstance(config.grid_shape, str) else "auto"
        if config.box is not None:
            generator, (center, size) = "your box", config.box
        else:
            generator = GENERATORS[0] if shape == "auto" else (shape if shape in GRID_SHAPES else "box")
            center, size = cls.box_center, cls.box_size
        o = config.orientation
        return cls(generator=generator, step_mm=tuple(round(float(v) * 1000.0, 3) for v in step),
                   box_center=tuple(float(v) for v in center), box_size=tuple(float(v) for v in size), down=tuple(o.down),
                   tilt_step_deg=o.tilt_step_deg, roll_step_deg=o.roll_step_deg, max_tilt_deg=o.max_tilt_deg)


def _num(v) -> str:
    return f"{float(v) + 0.0:.4g}"  # +0.0: never "-0"


def config_python(config: ReachConfig, base: ReachConfig | None = None) -> str:
    """The Python that asks for `config`: only the fields that differ from `ReachConfig()` (or from `base`)."""
    ref = base or ReachConfig()
    parts = []
    if config.step is not None:
        s = config.step
        parts.append("step=" + (_num(s[0]) if len(set(s)) == 1 else f"({', '.join(_num(v) for v in s)})"))
    if config.grid_shape != "auto":
        parts.append(f"grid_shape={config.grid_shape!r}")
    if config.box is not None:
        c, z = config.box
        parts.append(f"box=(({', '.join(_num(v) for v in c)}), ({', '.join(_num(v) for v in z)}))")
    for name in ("n_fk", "seed", "joint_cells", "floor_z", "singular_tol"):
        if getattr(config, name) != getattr(ReachConfig(), name):
            parts.append(f"{name}={getattr(config, name)!r}")
    o, d = config.orientation, OrientationConfig()
    oparts = []
    if tuple(round(v, 6) for v in o.down) != tuple(round(v, 6) for v in d.down):
        oparts.append(f"down=({', '.join(_num(v) for v in o.down)})")
    for name in ("tilt_step_deg", "roll_step_deg", "max_tilt_deg"):
        if getattr(o, name) != getattr(d, name):
            oparts.append(f"{name}={_num(getattr(o, name))}")
    if oparts:
        parts.append("orientation=reach.OrientationConfig(\n        " + ",\n        ".join(oparts) + ",\n    )")
    del ref
    # WHY one field per line: the panel is narrow, and a one-line call scrolled out of sight
    if not parts:
        return "reach.analyze(arm, reach.ReachConfig())"
    return "reach.analyze(arm, reach.ReachConfig(\n    " + ",\n    ".join(parts) + ",\n))"


# --------------------------------------------------------------------------------------------- joint-map pictures


@dataclass(frozen=True)
class MapFrame:
    """Where a joint map's axes sit in its rendered picture: pixel box (image rows from the top) and the data range in
    degrees. Maps a posture to a pixel (the marker) and a click (fractions of the picture) back to joint angles."""

    width: int
    height: int
    x_px: tuple[float, float]  # left, right column of the axes
    y_px: tuple[float, float]  # top, bottom row of the axes
    x_deg: tuple[float, float]  # data at left, right
    y_deg: tuple[float, float]  # data at bottom, top

    @classmethod
    def of(cls, fig, ax) -> MapFrame:
        """Read from a drawn matplotlib figure (call after canvas.draw, before figure_rgb closes it)."""
        fig.canvas.draw()
        h, w = np.asarray(fig.canvas.buffer_rgba()).shape[:2]
        bb = ax.get_window_extent()
        scale = w / fig.bbox.width if fig.bbox.width else 1.0
        x0, x1 = bb.x0 * scale, bb.x1 * scale
        y_top, y_bottom = h - bb.y1 * scale, h - bb.y0 * scale
        return cls(int(w), int(h), (float(x0), float(x1)), (float(y_top), float(y_bottom)),
                   tuple(float(v) for v in ax.get_xlim()), tuple(float(v) for v in ax.get_ylim()))

    def to_pixel(self, x_deg: float, y_deg: float) -> tuple[float, float] | None:
        """(column, row) of a posture's two joint angles, None when off the picture's axes."""
        fx = (x_deg - self.x_deg[0]) / (self.x_deg[1] - self.x_deg[0])
        fy = (y_deg - self.y_deg[0]) / (self.y_deg[1] - self.y_deg[0])
        if not (0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0):
            return None
        return self.x_px[0] + fx * (self.x_px[1] - self.x_px[0]), self.y_px[1] - fy * (self.y_px[1] - self.y_px[0])

    def from_fraction(self, fx: float, fy: float) -> tuple[float, float] | None:
        """A click at (fx, fy) of the picture's width/height (from its top-left) -> the two joint angles (deg); None
        outside the axes."""
        col, row = fx * self.width, fy * self.height
        ax_ = (col - self.x_px[0]) / (self.x_px[1] - self.x_px[0])
        ay = (self.y_px[1] - row) / (self.y_px[1] - self.y_px[0])
        if not (-0.01 <= ax_ <= 1.01 and -0.01 <= ay <= 1.01):
            return None
        ax_, ay = float(np.clip(ax_, 0, 1)), float(np.clip(ay, 0, 1))
        return (self.x_deg[0] + ax_ * (self.x_deg[1] - self.x_deg[0]), self.y_deg[0] + ay * (self.y_deg[1] - self.y_deg[0]))


def mark(img: np.ndarray, pixel, color=(255, 196, 0), radius: int = 14, frame: MapFrame | None = None) -> np.ndarray:
    """A copy of `img` with a ring at (column, row), the selected posture on a joint map, and (given its `frame`) a
    crosshair across the axes so the two joint values read off both axes. WHY this big: the picture is shown at about
    half its pixel size in the panel, and a 7 px ring vanished there."""
    out = np.array(img, copy=True)
    if pixel is None:
        return out
    h, w = out.shape[:2]
    cx, cy = float(pixel[0]), float(pixel[1])
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - cx, yy - cy)
    if frame is not None:
        inside = (xx >= frame.x_px[0]) & (xx <= frame.x_px[1]) & (yy >= frame.y_px[0]) & (yy <= frame.y_px[1])
        dash = ((xx + yy) // 6) % 2 == 0
        line = inside & dash & ((np.abs(xx - cx) <= 1.0) | (np.abs(yy - cy) <= 1.0)) & (r > radius + 3)
        out[line] = (20, 20, 20)
    out[(r >= radius - 3.0) & (r <= radius + 3.0)] = (20, 20, 20)
    out[(r >= radius - 1.6) & (r <= radius + 1.6)] = color
    out[r <= 2.5] = (20, 20, 20)
    return out


def parse_pair(text: str) -> tuple[float, float] | None:
    """``"-45, 90"`` -> (-45.0, 90.0); None for anything else."""
    try:
        parts = [float(v) for v in str(text).replace(";", ",").replace("°", "").split(",") if v.strip()]
    except ValueError:
        return None
    return (parts[0], parts[1]) if len(parts) == 2 and all(np.isfinite(parts)) else None


__all__ = ["Answer", "GENERATORS", "MapFrame", "PointAnswers", "PointsFields", "closest_working", "config_python", "mark",
           "parse_pair", "step_index", "step_label"]
