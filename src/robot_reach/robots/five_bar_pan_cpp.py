"""`FiveBarPanIK` compiled: the C++ twin of robot_reach.robots.five_bar_pan, with the same outside.

`FiveBarPanIKCpp(arm)` has `FiveBarPanIK`'s public names (``arm``, ``solve``, ``fk``, ``solve_batch``) and
returns the same objects (`PanSolution`, numpy arrays) holding the same floats, bit for bit
(tests/test_cpp_parity_five_bar_pan.py). The maths is ``cpp/five_bar_pan.hpp`` (header-only C++17, stdlib,
no allocation per solve); ``cpp/five_bar_pan_capi.cpp`` is its C ABI.

WHY ctypes and a compile on first use (as robot_controllers' joint_trajectory_cpp): no new Python dependency and
no build backend change. The sources ship inside the package; the first use builds
``librobot_reach_five_bar_pan-<hash>.so`` into the cache (``$ROBOT_REACH_CACHE``, else
``$XDG_CACHE_HOME/robot_reach``, else ``~/.cache/robot_reach``), keyed by the sources and flags, so an edit
rebuilds. ``$ROBOT_REACH_FIVE_BAR_PAN_LIB`` points at a library built elsewhere.

WHY `solve_batch`: a ctypes call costs about a microsecond of Python around a few-microsecond solve, so N targets
in one call (an (N, 16) input block) is what a planner that knows its targets up front should use.

WHY `dot_fused` (probed once, `numpy_dot_is_fused`): the Python reference's vector norms are numpy's dot, whose
last bit depends on the OpenBLAS kernel this CPU gets (an fma chain on Zen 4 / SkylakeX, a plain sum on the mini
PC's Haswell-class N95). The C++ asks numpy which one it is, so the twin matches the reference on every machine.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

from .five_bar_pan import SOLUTION_FIELDS, WHY_CODES, FiveBarPanArm, PanSolution, _batch_rows

CPP_DIR = Path(__file__).resolve().parent / "cpp"
SOURCES = (CPP_DIR / "five_bar_pan.hpp", CPP_DIR / "five_bar_pan_capi.cpp")
ABI_VERSION = 1
INPUTS = 16
# WHY these flags: -ffp-contract=off keeps every a * b + c unfused (the Python's rounding; the header writes the
# fused products numpy does as std::fma), -fno-builtin keeps pow(x, 2) and sin/cos calls going to the same
# glibc functions CPython calls, -O2 without -ffast-math keeps IEEE semantics (NaN branches as the Python's).
COMPILE_FLAGS = ("-std=c++17", "-O2", "-fPIC", "-shared", "-ffp-contract=off", "-fno-fast-math", "-fno-builtin")

_library: ctypes.CDLL | None = None
_library_lock = threading.Lock()
_dot_fused: int | None = None


def cache_dir() -> Path:
    if os.environ.get("ROBOT_REACH_CACHE"):
        return Path(os.environ["ROBOT_REACH_CACHE"])
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "robot_reach"


def _compiler() -> str:
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)  # type: ignore[return-value]
    raise RuntimeError("five_bar_pan_cpp needs a C++17 compiler (c++, g++ or clang++) to build on first use, or "
                       "ROBOT_REACH_FIVE_BAR_PAN_LIB pointing at a built library")


def build_library() -> Path:
    """Build (once per source + flags hash) and return the shared library's path."""

    compiler = _compiler()
    digest = hashlib.sha256()
    for source in SOURCES:
        digest.update(source.read_bytes())
    digest.update(" ".join((compiler, *COMPILE_FLAGS)).encode())
    target = cache_dir() / f"librobot_reach_five_bar_pan-{digest.hexdigest()[:16]}.so"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        built = Path(scratch) / target.name
        result = subprocess.run([compiler, *COMPILE_FLAGS, "-I", str(CPP_DIR), str(SOURCES[1]), "-o", str(built)],
                                capture_output=True, text=True, check=False)
        if result.returncode != 0:
            first = (result.stderr.strip().splitlines() or ["(no output)"])[0]
            raise RuntimeError(f"five_bar_pan_cpp: the compiler refused the sources: {first}")
        os.replace(built, target)  # atomic: a parallel build of the same hash lands the same bytes
    return target


def load_library() -> ctypes.CDLL:
    global _library
    with _library_lock:
        if _library is not None:
            return _library
        path = os.environ.get("ROBOT_REACH_FIVE_BAR_PAN_LIB") or str(build_library())
        library = ctypes.CDLL(path)
        if library.rr_fbp_abi_version() != ABI_VERSION:
            raise RuntimeError(f"{path} speaks ABI {library.rr_fbp_abi_version()}, this adapter {ABI_VERSION}")
        p, i, n = ctypes.c_void_p, ctypes.c_int, ctypes.c_long
        library.rr_fbp_solve.argtypes = (p, i, p, p)
        library.rr_fbp_solve.restype = None
        library.rr_fbp_solve_batch.argtypes = (p, i, n, p, p)
        library.rr_fbp_solve_batch.restype = None
        library.rr_fbp_fk.argtypes = (p, i, p, p)
        library.rr_fbp_fk.restype = None
        for name in ("rr_fbp_py_hypot", "rr_fbp_py_mod", "rr_fbp_py_atan2"):
            getattr(library, name).argtypes = (ctypes.c_double, ctypes.c_double)
            getattr(library, name).restype = ctypes.c_double
        _library = library
        return library



def exact_fma(a: float, b: float, c: float) -> float:
    """a * b + c with one rounding: math.fma on Python 3.13+, else the exact rational sum rounded once (Fraction -> float rounds
    correctly), the same float for finite inputs. WHY: robot_reach supports Python 3.11 and the N95 box runs 3.12 (no math.fma)."""
    fma = getattr(math, "fma", None)
    if fma is not None:
        return fma(a, b, c)
    from fractions import Fraction

    return float(Fraction(a) * Fraction(b) + Fraction(c))


def numpy_dot_is_fused() -> int:
    """1 when this process's np.dot of two 3-vectors rounds as an fma chain, 0 when as a plain sum (probed once)."""

    global _dot_fused
    if _dot_fused is None:
        rng = np.random.default_rng(20261204)
        fused = plain = 0
        for _ in range(64):
            x, y = rng.standard_normal(3), rng.standard_normal(3)
            d = float(np.dot(x, y))
            fused += d == exact_fma(x[2], y[2], exact_fma(x[1], y[1], exact_fma(x[0], y[0], 0.0)))
            plain += d == ((0.0 + x[0] * y[0]) + x[1] * y[1]) + x[2] * y[2]
        if fused == 64:
            _dot_fused = 1
        elif plain == 64:
            _dot_fused = 0
        else:
            raise RuntimeError(f"np.dot rounds as neither an fma chain ({fused}/64) nor a plain sum ({plain}/64): the C++ twin "
                               "cannot match numpy here")
    return _dot_fused


def cpp_available(*args, **kwargs) -> str:
    """robot_msgs.language's check for FiveBarPanIKCpp: "" when it can run here, else one sentence why not."""

    try:
        load_library()
        numpy_dot_is_fused()
    except Exception as error:  # noqa: BLE001 - the sentence is the answer
        return f"five_bar_pan_cpp cannot run here: {error}"
    return ""


def _solution(row: np.ndarray) -> PanSolution:
    if row[0] == 0.0:
        return PanSolution(False, WHY_CODES[int(row[1])], float(row[2]), family=int(row[23]), elbow=int(row[24]),
                           shoulder=int(row[25]))
    return PanSolution(True, "", 0.0, j1=float(row[3]), j4=row[4:6], tree=row[6:10], motors=row[10:12], w=row[12:15],
                       gamma=float(row[15]), psi=float(row[16]), theta=float(row[17]), tcp=row[18:21], fold_margin=float(row[21]),
                       tilt=float(row[22]), family=int(row[23]), elbow=int(row[24]), shoulder=int(row[25]))


class FiveBarPanIKCpp:
    """`five_bar_pan.FiveBarPanIK` in C++: same constructor, methods and results."""

    language = "cpp"

    def __init__(self, arm: FiveBarPanArm | None = None) -> None:
        self.arm = arm if arm is not None else FiveBarPanArm()
        self._lib = load_library()
        self._fused = numpy_dot_is_fused()
        self._packed = (ctypes.c_double * 30)(*self.arm.packed())
        self._arm_p = ctypes.addressof(self._packed)
        self._in = (ctypes.c_double * INPUTS)()
        self._in_p = ctypes.addressof(self._in)
        self._out = (ctypes.c_double * SOLUTION_FIELDS)()
        self._out_p = ctypes.addressof(self._out)
        self._fk_in = (ctypes.c_double * 10)()
        self._fk_out = (ctypes.c_double * 9)()
        self._lock = threading.Lock()  # the per-call buffers are the instance's

    def solve(self, tcp, psi: float, theta: float, *, mount_yaw: float = 0.0, j1: float | None = None, family: int = 1,
              iterations: int = 12, tilt: float = 0.0, belt_rotvec=None, elbow: int = -1, shoulder: int = 1) -> PanSolution:
        x, y, z = (float(v) for v in tcp)
        bx, by, bz = (0.0, 0.0, 0.0) if belt_rotvec is None else (float(v) for v in belt_rotvec)
        with self._lock:
            self._in[:] = (x, y, z, float(psi), float(theta), float(mount_yaw), 0.0 if j1 is None else 1.0,
                           0.0 if j1 is None else float(j1), float(family), float(iterations), float(tilt), bx, by, bz,
                           float(elbow), float(shoulder))
            self._lib.rr_fbp_solve(self._arm_p, self._fused, self._in_p, self._out_p)
            row = np.array(self._out)
        return _solution(row)

    def fk(self, j1: float, j4_xy, j2: float, j3: float, w, theta: float, mount_yaw: float = 0.0):
        w1, w2, w3 = (float(v) for v in w)
        with self._lock:
            self._fk_in[:] = (float(j1), float(j4_xy[0]), float(j4_xy[1]), float(j2), float(j3), w1, w2, w3, float(theta),
                              float(mount_yaw))
            self._lib.rr_fbp_fk(self._arm_p, self._fused, ctypes.addressof(self._fk_in), ctypes.addressof(self._fk_out))
            out = np.array(self._fk_out)
        return out[0:3], out[3:6], out[6:9]

    def solve_batch(self, tcp, psi, theta, *, mount_yaw=0.0, j1=None, family=1, iterations: int = 12, tilt=0.0,
                    belt_rotvec=None, elbow=-1, shoulder=1) -> np.ndarray:
        """`FiveBarPanIK.solve_batch`: (N, 26) rows, one C++ call."""

        tcp, psi, theta, mount, j1s, family, tilt, elbow, shoulder = _batch_rows(tcp, psi, theta, mount_yaw, j1, family, tilt,
                                                                                 elbow, shoulder)
        n = len(tcp)
        block = np.empty((n, INPUTS))
        block[:, 0:3] = tcp
        block[:, 3], block[:, 4], block[:, 5] = psi, theta, mount
        block[:, 6] = ~np.isnan(j1s)
        block[:, 7] = np.where(np.isnan(j1s), 0.0, j1s)
        block[:, 8], block[:, 9], block[:, 10] = family, float(iterations), tilt
        block[:, 11:14] = np.zeros(3) if belt_rotvec is None else np.asarray(belt_rotvec, dtype=float)
        block[:, 14], block[:, 15] = elbow, shoulder
        out = np.empty((n, SOLUTION_FIELDS))
        self._lib.rr_fbp_solve_batch(self._arm_p, self._fused, n, block.ctypes.data, out.ctypes.data)
        return out


def py_hypot(a: float, b: float) -> float:
    return load_library().rr_fbp_py_hypot(a, b)


def py_mod(a: float, b: float) -> float:
    return load_library().rr_fbp_py_mod(a, b)


def py_atan2(y: float, x: float) -> float:
    return load_library().rr_fbp_py_atan2(y, x)
