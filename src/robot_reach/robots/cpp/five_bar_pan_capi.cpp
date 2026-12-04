// The C ABI of five_bar_pan.hpp for robot_reach.robots.five_bar_pan_cpp (ctypes).
#include "five_bar_pan.hpp"

using namespace robot_reach::five_bar_pan;

extern "C" {

int rr_fbp_abi_version() { return 1; }

// in: tcp x, y, z, psi, theta, mount, has_j1, j1, family, iterations, tilt, belt x, y, z, elbow, shoulder (16 doubles)
void rr_fbp_solve(const double* arm, int dot_fused, const double* in, double* out) {
  solve(*reinterpret_cast<const Arm*>(arm), dot_fused != 0, in, in[3], in[4], in[5], in[6] != 0.0, in[7],
        static_cast<int>(in[8]), static_cast<int>(in[9]), in[10], in + 11, static_cast<int>(in[14]),
        static_cast<int>(in[15]), out);
}

// n rows of 16 inputs (rr_fbp_solve's layout) -> n rows of 26
void rr_fbp_solve_batch(const double* arm, int dot_fused, long n, const double* in, double* out) {
  const Arm& a = *reinterpret_cast<const Arm*>(arm);
  for (long i = 0; i < n; i++) {
    const double* r = in + 16 * i;
    solve(a, dot_fused != 0, r, r[3], r[4], r[5], r[6] != 0.0, r[7], static_cast<int>(r[8]), static_cast<int>(r[9]), r[10],
          r + 11, static_cast<int>(r[14]), static_cast<int>(r[15]), out + kSolutionSize * i);
  }
}

// in: j1, j4 x, j4 y, j2, j3, w1, w2, w3, theta, mount (10 doubles) -> out 9
void rr_fbp_fk(const double* arm, int dot_fused, const double* in, double* out) {
  fk(*reinterpret_cast<const Arm*>(arm), dot_fused != 0, in[0], in[1], in[2], in[3], in[4], in + 5, in[8], in[9], out);
}

// primitives, for the parity tests of Python's arithmetic
double rr_fbp_py_hypot(double a, double b) { return py_hypot(a, b); }
double rr_fbp_py_mod(double a, double b) { return py_mod(a, b); }
double rr_fbp_py_atan2(double y, double x) { return py_atan2(y, x); }
}
