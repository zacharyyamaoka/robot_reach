# The five-bar pan arm's IK in robot_reach: the one-line hook

bam_rack_twin's `hardware/full_arm_pan.py` (`solve`, `fk`, `rodrigues`, `tilt_rotation`, and the five-bar maths it
calls in bam_fivebar and five_bar) now has a home here: `robot_reach.robots.five_bar_pan` (Python reference,
`FiveBarPanIK`) and `robot_reach.robots.five_bar_pan_cpp` (its C++ twin, `FiveBarPanIKCpp`, header
`robots/cpp/five_bar_pan.hpp`). Same inputs, same floats, bit for bit — to the pinned full_arm_pan on ~5000 calls
recorded from a twin pick, and C++ to Python on those plus 20000 random targets over every branch and refusal
(tests/test_five_bar_pan_parity.py, tests/test_cpp_parity_five_bar_pan.py, tests/test_five_bar_pan_hook.py).

## The hook

In `bam_rack_twin/hardware/full_arm_pan.py`, after `reach_z` (any line below `def solve` works; everything that calls
`solve` reads the module's global at call time):

```python
from robot_reach.robots.five_bar_pan_hook import drop_in_solve; solve = drop_in_solve(PanPose, belt_rotvec=lambda: _BELT_ROTVEC_BASE, mount_yaw_rad=mount_yaw_rad)  # noqa: E402,E702 - robot_reach's IK; ROBOT_LANGUAGE=cpp runs its C++ twin
```

- `drop_in_solve` returns a function with `solve`'s exact signature
  (`bench, tcp, psi, theta, *, claw_yaw_deg=0, j1=None, family=1, iterations=12, tilt=0.0`) that returns the same
  `PanPose` (or None). The planner keeps its own pose class, belt global and claw-yaw words; robot_reach imports
  nothing of bam_rack_twin.
- **The language line:** `ROBOT_LANGUAGE=cpp` in the box's environment (release/arm/arm_env.json) runs the C++
  twin; unset or `python` runs the Python reference. Or pass `language=LANGUAGE` (a word, a dict keyed by part,
  or a `robot_msgs.language.Language`; the part is named `five_bar_pan_ik`). `solve.language.report()` prints what
  ran and why.
- The bench's numbers are read from the `bench` passed in (`FiveBarPanArm.from_bench`); the wrist's are
  bam_fb_v2's (`FiveBarPanArm` defaults, from full_arm_pan's constants on 2026-12-04).
- The C++ twin compiles on first use into `~/.cache/robot_reach` (`$ROBOT_REACH_CACHE`), or loads
  `$ROBOT_REACH_FIVE_BAR_PAN_LIB`; it needs `c++` on the box the first time.
- robot_reach must be a **source checkout** on the box's `PYTHONPATH` (the line reads `robot-sdk.toml` beside it;
  installed from a wheel it runs Python and says so).

`_solve_detail` (the `nearest` drawing for `full_arm_ik.solve_all`) stays in full_arm_pan; `FiveBarPanIK.solve`
takes `elbow` and `shoulder` too, so solve_all can move later.

## What it buys (2026-12-04, workstation, twin pick, `pick_lift_drop_twin_1201 --cycles 3 --session-grasp-pipeline=heightmap`)

See the robot-sdk-cpp-migration report for the per-stage table. Per solve: Python ~600 µs, C++ ~17 µs through the
wrapper (~5 µs for the C call itself; `solve_batch` ~5 µs per row).

## Bit-exactness, and where it depends on the machine

numpy's 3x3 products are fma chains, and `np.dot` (the vector norm in `rodrigues` / `fk`) rounds as an fma chain on
Zen 4 / SkylakeX OpenBLAS kernels but as a plain sum on Haswell-class CPUs such as the mini PC's N95. The C++ asks
numpy which (`five_bar_pan_cpp.numpy_dot_is_fused`) and matches it, so it equals the Python on whichever machine it
runs. The fixture's stored outputs were computed on the workstation (fused); on a plain-sum machine those two tests
skip with that reason, and the C++-vs-Python tests still run.
