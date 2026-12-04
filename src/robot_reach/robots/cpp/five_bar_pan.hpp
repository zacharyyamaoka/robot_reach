// five_bar_pan.hpp: robot_reach.robots.five_bar_pan's solve and fk in C++17, header-only, stdlib only, no
// allocation. The C++ twin of the Python reference (five_bar_pan.py), held to it bit for bit by
// tests/test_cpp_parity_five_bar_pan.py.
//
// WHY every operation below is spelled the way it is (the "same floats" contract):
// - Compile with -ffp-contract=off -fno-fast-math -fno-builtin: no fused multiply-add the Python does not do,
//   IEEE NaN/zero semantics, and every libm call (sin, cos, acos, atan2, pow, fmod) goes to the same glibc
//   function CPython calls (no compile-time folding of pow(x, 2) into x * x, no sin/cos merged into sincos).
// - numpy's 3x3 @ 3x3 is, per element, fma(a2, b2, fma(a1, b1, fma(a0, b0, +0))); numpy's 3x3 @ 3 is
//   fma(a2, x2, fma(a0, x0, fma(a1, x1, +0))) (measured on numpy 2.5.4, 2026-12-04, on the Zen 4 and the Haswell
//   OpenBLAS kernels alike, signed zeros included). np.dot of two 3-vectors depends on the OpenBLAS kernel the
//   CPU gets: an fma chain from +0 (Zen / SkylakeX) or a plain sum from +0 (Haswell, the mini PC's N95), so the
//   adapter probes numpy once and passes `dot_fused`.
// - Python's math.hypot is CPython's own correctly-rounded vector_norm, not libm's hypot (py_hypot below);
//   Python's float % is fmod with a sign fix (py_mod); min / max / clamp follow the builtins' NaN behaviour
//   (the first argument is kept unless the comparison is true); math.atan2 has CPython's special cases.
// - Comparisons are written exactly as the Python writes them (never negated), so NaN takes the same branch.
#pragma once

#include <cfloat>
#include <cmath>

namespace robot_reach {
namespace five_bar_pan {

constexpr double kPi = 3.141592653589793;
constexpr double kTau = 2.0 * kPi;
constexpr int kArmSize = 30;
constexpr int kSolutionSize = 26;
constexpr int kFkSize = 9;

// The packed arm, FiveBarPanArm.packed()'s order.
struct Arm {
  double l1, l2, c1, c2, shoulder, elbow, elbow_offset, closure_branch, secondary_branch;
  double p14[3], p17[3];
  double pad_x, hinge_y, tip_r, w1_depth;
  double j1_axis_y, j1_axis_z;
  double b2p[9];
};
static_assert(sizeof(Arm) == kArmSize * sizeof(double), "Arm must be 30 packed doubles");

struct M3 {
  double m[3][3];
};
struct V3 {
  double v[3];
};

// ------------------------------------------------------------------------------------------- Python's arithmetic
inline double py_min(double a, double b) { return (b < a) ? b : a; }
inline double py_max(double a, double b) { return (b > a) ? b : a; }
inline double py_max3(double a, double b, double c) { return py_max(py_max(a, b), c); }
inline double clamp_unit(double v) { return py_max(-1.0, py_min(1.0, v)); }

inline double py_mod(double vx, double wx) {
  double mod = std::fmod(vx, wx);
  if (mod != 0.0 || std::isnan(mod)) {
    if ((wx < 0) != (mod < 0)) mod += wx;
  } else {
    mod = std::copysign(0.0, wx);
  }
  return mod;
}

inline double py_atan2(double y, double x) {
  if (std::isnan(x) || std::isnan(y)) return NAN;
  if (std::isinf(y)) {
    if (std::isinf(x)) {
      if (std::copysign(1., x) == 1.) return std::copysign(0.25 * kPi, y);
      return std::copysign(0.75 * kPi, y);
    }
    return std::copysign(0.5 * kPi, y);
  }
  if (std::isinf(x) || y == 0.) {
    if (std::copysign(1., x) == 1.) return std::copysign(0., y);
    return std::copysign(kPi, y);
  }
  return std::atan2(y, x);
}

// CPython 3.14 math.hypot (mathmodule.c vector_norm, n = 2): exact scaling, Dekker products, one correction.
struct DL {
  double hi, lo;
};
inline DL dl_mul(double x, double y) {
  double z = x * y;
  double zz = std::fma(x, y, -z);
  return {z, zz};
}
inline DL dl_fast_sum(double a, double b) {
  double x = a + b;
  double z = x - a;
  double y = b - z;
  return {x, y};
}
inline double vector_norm(int n, double* vec, double max, bool found_nan) {
  double x, h, scale, csum = 1.0, frac1 = 0.0, frac2 = 0.0;
  DL pr, sm;
  int max_e;
  if (std::isinf(max)) return max;
  if (found_nan) return NAN;
  if (max == 0.0 || n <= 1) return max;
  std::frexp(max, &max_e);
  if (max_e < -1023) {
    for (int i = 0; i < n; i++) vec[i] /= DBL_MIN;
    return DBL_MIN * vector_norm(n, vec, max / DBL_MIN, found_nan);
  }
  scale = std::ldexp(1.0, -max_e);
  for (int i = 0; i < n; i++) {
    x = vec[i];
    x *= scale;
    pr = dl_mul(x, x);
    sm = dl_fast_sum(csum, pr.hi);
    csum = sm.hi;
    frac1 += pr.lo;
    frac2 += sm.lo;
  }
  h = std::sqrt(csum - 1.0 + (frac1 + frac2));
  pr = dl_mul(-h, h);
  sm = dl_fast_sum(csum, pr.hi);
  csum = sm.hi;
  frac1 += pr.lo;
  frac2 += sm.lo;
  x = csum - 1.0 + (frac1 + frac2);
  h += x / (2.0 * h);
  return h / scale;
}
inline double py_hypot(double a, double b) {
  double vec[2] = {std::fabs(a), std::fabs(b)};
  double max = 0.0;
  bool found_nan = false;
  for (double& x : vec) {
    found_nan |= std::isnan(x);
    if (x > max) max = x;
  }
  return vector_norm(2, vec, max, found_nan);
}

// ------------------------------------------------------------------------------------------- numpy's products
inline M3 mm(const M3& a, const M3& b) {
  M3 r;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      r.m[i][j] = std::fma(a.m[i][2], b.m[2][j], std::fma(a.m[i][1], b.m[1][j], std::fma(a.m[i][0], b.m[0][j], 0.0)));
  return r;
}
inline V3 mv(const M3& a, const double* x) {
  V3 r;
  for (int i = 0; i < 3; i++) r.v[i] = std::fma(a.m[i][2], x[2], std::fma(a.m[i][0], x[0], std::fma(a.m[i][1], x[1], 0.0)));
  return r;
}
inline double dot3(const double* x, const double* y, bool fused) {
  if (fused) return std::fma(x[2], y[2], std::fma(x[1], y[1], std::fma(x[0], y[0], 0.0)));
  return ((0.0 + x[0] * y[0]) + x[1] * y[1]) + x[2] * y[2];
}
inline M3 b2p_of(const Arm& arm) {
  M3 r;
  for (int i = 0; i < 9; i++) r.m[i / 3][i % 3] = arm.b2p[i];
  return r;
}

// ------------------------------------------------------------------------------------------- the five-bar
inline double wrap(double angle) { return py_mod(angle + kPi, 2.0 * kPi) - kPi; }

// five_bar.rr_ik: false on failure (q1 = q2 = 0)
inline bool rr_ik(double L1, double L2, double x, double y, int branch, double& q1, double& q2) {
  q1 = 0.0;
  q2 = 0.0;
  if (L1 <= 0.0 || L2 <= 0.0 || !(branch == -1 || branch == 1)) return false;
  double d = py_hypot(x, y);
  if (d < 1e-12) return false;
  if (d < std::fabs(L1 - L2) - 1e-12 || d > L1 + L2 + 1e-12) return false;
  double C = (std::pow(L1, 2.0) + std::pow(d, 2.0) - std::pow(L2, 2.0)) / (2.0 * L1 * d);
  double B = (std::pow(L1, 2.0) + std::pow(L2, 2.0) - std::pow(d, 2.0)) / (2.0 * L1 * L2);
  if (C < -1.0 - 1e-12 || C > 1.0 + 1e-12) return false;
  if (B < -1.0 - 1e-12 || B > 1.0 + 1e-12) return false;
  double base_angle = py_atan2(y, x);
  double c = std::acos(clamp_unit(C));
  double b = std::acos(clamp_unit(B));
  q1 = base_angle - branch * c;
  q2 = branch * (kPi - b);
  return true;
}

inline bool forward_j3_c2(const Arm& arm, double j2, double c1, double& j3_out, double& c2_out) {
  double x_l1 = std::cos(j2) * arm.l1;
  double y_l1 = std::sin(j2) * arm.l1;
  double x_c1 = std::cos(c1) * arm.c1;
  double y_c1 = std::sin(c1) * arm.c1;
  x_l1 += arm.shoulder;
  double theta2, theta_coupler;
  if (!rr_ik(arm.c2, arm.elbow, x_l1 - x_c1, y_l1 - y_c1, static_cast<int>(arm.closure_branch), theta2, theta_coupler))
    return false;
  double c2 = theta2 - c1;
  double theta3 = theta2 + (kPi + theta_coupler);
  double j3 = (theta3 - (kPi - arm.elbow_offset)) - j2;
  j3_out = wrap(j3);
  c2_out = wrap(c2);
  return true;
}

// bam_fivebar.inverse_pose -> pose (j2, j3, c1, c2)
inline bool inverse_pose(const Arm& arm, double j2, double j3, double* pose) {
  double theta_elbow = kPi + j3 - arm.elbow_offset;
  double x1 = std::cos(j2) * arm.l1;
  double y1 = std::sin(j2) * arm.l1;
  double x2 = x1 + std::cos(j2 + theta_elbow) * arm.elbow;
  double y2 = y1 + std::sin(j2 + theta_elbow) * arm.elbow;
  x2 += arm.shoulder;
  double c1, unused;
  if (!rr_ik(arm.c1, arm.c2, x2, y2, static_cast<int>(arm.secondary_branch), c1, unused)) return false;
  c1 = wrap(c1);
  double cj3, cc2;
  if (!forward_j3_c2(arm, j2, c1, cj3, cc2)) return false;
  if (std::fabs(wrap(cj3 - j3)) > 1e-7) return false;
  pose[0] = j2;
  pose[1] = j3;
  pose[2] = c1;
  pose[3] = cc2;
  return true;
}

inline double fold_margin(const Arm& arm, double j2, double j3, double c1) {
  double ex = arm.shoulder + arm.l1 * std::cos(j2), ey = arm.l1 * std::sin(j2);
  double lever = j2 + j3 + kPi - arm.elbow_offset;
  double pin_x = ex + arm.elbow * std::cos(lever), pin_y = ey + arm.elbow * std::sin(lever);
  double radius = py_hypot(pin_x, pin_y);
  double inner = std::fabs(arm.c1 - arm.c2), outer = arm.c1 + arm.c2;
  double secondary = py_min(radius - inner, outer - radius) / (outer - inner);
  double elbow_x = arm.shoulder + arm.l1 * std::cos(j2), elbow_y = arm.l1 * std::sin(j2);
  double tip_x = arm.c1 * std::cos(c1), tip_y = arm.c1 * std::sin(c1);
  double distance = py_hypot(elbow_x - tip_x, elbow_y - tip_y);
  inner = std::fabs(arm.c2 - arm.elbow);
  outer = arm.c2 + arm.elbow;
  double closure = py_min(distance - inner, outer - distance) / (outer - inner);
  return py_min(secondary, closure);
}

// why: 0 "", 1 "reach", 2 "assembly"
inline bool five_bar_at(const Arm& arm, double x, double y, int elbow, double* pose, int& why, double& miss) {
  double d = py_hypot(x - arm.shoulder, y);
  miss = py_max3(std::fabs(arm.l1 - arm.l2) - d, d - (arm.l1 + arm.l2), 0.0);
  double j2, j3;
  if (!rr_ik(arm.l1, arm.l2, x - arm.shoulder, y, elbow, j2, j3)) {
    why = 1;
    return false;
  }
  bool ok = inverse_pose(arm, wrap(j2), j3, pose);
  why = miss > 0.0 ? 1 : (ok ? 0 : 2);
  return ok;
}

// ------------------------------------------------------------------------------------------- wrist and J1
inline M3 eye3() { return M3{{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}}; }
inline M3 rx(double a) {
  double c = std::cos(a), s = std::sin(a);
  return M3{{{1.0, 0.0, 0.0}, {0.0, c, -s}, {0.0, s, c}}};
}
inline M3 ry(double a) {
  double c = std::cos(a), s = std::sin(a);
  return M3{{{c, 0.0, s}, {0.0, 1.0, 0.0}, {-s, 0.0, c}}};
}

inline M3 rodrigues(const double* v, bool dot_fused) {
  double angle = std::sqrt(dot3(v, v, dot_fused));
  if (angle < 1e-15) return eye3();
  double k[3] = {v[0] / angle, v[1] / angle, v[2] / angle};
  M3 K{{{0.0, -k[2], k[1]}, {k[2], 0.0, -k[0]}, {-k[1], k[0], 0.0}}};
  M3 KK = mm(K, K);
  double s = std::sin(angle), c1 = 1.0 - std::cos(angle);
  M3 e = eye3(), r;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) r.m[i][j] = (e.m[i][j] + s * K.m[i][j]) + c1 * KK.m[i][j];
  return r;
}

inline M3 tilt_rotation(const double* belt_rotvec, double tilt, bool dot_fused) {
  double v[3] = {tilt * belt_rotvec[0], tilt * belt_rotvec[1], tilt * belt_rotvec[2]};
  return rodrigues(v, dot_fused);
}

inline M3 claw_world_rotation(double psi, double theta, double tilt, double lean, const double* belt, bool dot_fused) {
  const double b[3] = {0.0, 0.0, -1.0};
  const double o[3] = {-std::sin(psi), std::cos(psi), 0.0};
  // np.cross: a1*b2 - a2*b1, a2*b0 - a0*b2, a0*b1 - a1*b0
  double x[3] = {b[1] * o[2] - b[2] * o[1], b[2] * o[0] - b[0] * o[2], b[0] * o[1] - b[1] * o[0]};
  double h = 0.5 * theta;
  double ch = std::cos(h), sh = std::sin(h);
  double y[3], z[3];
  for (int i = 0; i < 3; i++) {
    y[i] = ch * b[i] - sh * o[i];
    z[i] = sh * b[i] + ch * o[i];
  }
  M3 frame{{{x[0], y[0], z[0]}, {x[1], y[1], z[1]}, {x[2], y[2], z[2]}}};
  if (lean != 0.0 || std::isnan(lean)) frame = mm(rx(-lean), frame);
  if (!(tilt != 0.0 || std::isnan(tilt))) return frame;
  return mm(tilt_rotation(belt, tilt, dot_fused), frame);
}

inline void tcp_in_hs3(const Arm& arm, double theta, double* out) {
  double h = 0.5 * theta;
  double r = arm.tip_r * std::cos(h);
  out[0] = arm.pad_x;
  out[1] = arm.hinge_y + r * std::cos(h);
  out[2] = r * std::sin(h);
}

inline V3 wrist_offset(const Arm& arm, double gamma, double w2, double w3_cad, double theta, M3* r3_out) {
  M3 r1 = ry(gamma);
  M3 r2 = mm(r1, rx(-w2));
  M3 r3 = mm(r2, ry(w3_cad));
  double hs3[3];
  tcp_in_hs3(arm, theta, hs3);
  V3 a = mv(r1, arm.p14), b = mv(r2, arm.p17), c = mv(r3, hs3);
  double offset[3];
  for (int i = 0; i < 3; i++) offset[i] = (a.v[i] + b.v[i]) + c.v[i];
  if (r3_out) *r3_out = r3;
  return mv(b2p_of(arm), offset);
}

inline void euler_yxy(const M3& R, int family, double& gamma, double& w2, double& w3) {
  double c2 = py_max(-1.0, py_min(1.0, R.m[1][1]));
  w2 = family * std::acos(c2);
  double s2 = std::sin(w2);
  if (std::fabs(s2) < 1e-12) s2 = 1e-12;
  gamma = py_atan2(-R.m[0][1] / s2, -R.m[2][1] / s2);
  w3 = py_atan2(-R.m[1][0] / s2, R.m[1][2] / s2);
}

inline void wrist_for(double j1, double psi, double theta, int family, double tilt, const double* belt, bool dot_fused,
                      double& gamma, double& w2, double& w3) {
  euler_yxy(mm(rx(j1), claw_world_rotation(psi, theta, tilt, 0.0, belt, dot_fused)), family, gamma, w2, w3);
}

inline V3 arm_to_world(const Arm& arm, const double* p, double j1) {
  double y0 = arm.j1_axis_y, z0 = arm.j1_axis_z;
  double c = std::cos(j1), s = std::sin(j1);
  double dy = p[1] - y0, dz = p[2] - z0;
  return V3{{p[0], y0 + c * dy - s * dz, z0 + s * dy + c * dz}};
}

// fk -> out[9]: tcp, bisector, opening (world plane frame)
inline void fk(const Arm& arm, bool dot_fused, double j1, double j4x, double j4y, double j2, double j3, const double* w,
               double theta, double mount, double* out) {
  double w1 = w[0], w2 = w[1], w3 = w[2];
  double gamma = std::remainder(w1 - (j2 + j3), kTau);
  M3 r3;
  V3 offset = wrist_offset(arm, gamma, w2, w3 + mount, theta, &r3);
  double p[3] = {j4x + offset.v[0], j4y + offset.v[1], arm.w1_depth + offset.v[2]};
  V3 tcp = arm_to_world(arm, p, j1);
  double h = 0.5 * theta;
  M3 rotate = mm(b2p_of(arm), rx(-j1));
  double vb[3] = {0.0, std::cos(h), std::sin(h)};
  double vo[3] = {0.0, -std::sin(h), std::cos(h)};
  V3 bis = mv(rotate, mv(r3, vb).v), opn = mv(rotate, mv(r3, vo).v);
  double nb = std::sqrt(dot3(bis.v, bis.v, dot_fused)), no = std::sqrt(dot3(opn.v, opn.v, dot_fused));
  for (int i = 0; i < 3; i++) {
    out[i] = tcp.v[i];
    out[3 + i] = bis.v[i] / nb;
    out[6 + i] = opn.v[i] / no;
  }
}

struct ResidualState {
  double gamma, w2, w3, offset[3], dd, y_arm, y_arm2;
};

// solve -> out[26] (five_bar_pan.solution_row's layout)
inline void solve(const Arm& arm, bool dot_fused, const double* tcp, double psi, double theta, double mount, bool has_j1,
                  double j1, int family, int iterations, double tilt, const double* belt, int elbow, int shoulder,
                  double* out) {
  for (int i = 0; i < kSolutionSize; i++) out[i] = NAN;
  out[0] = 0.0;
  out[1] = 0.0;
  out[2] = 0.0;
  out[22] = 0.0;  // an unreached PanSolution keeps tilt's default
  out[23] = family;
  out[24] = elbow;
  out[25] = shoulder;
  double x = tcp[0], y = tcp[1], z = tcp[2];
  double y0 = arm.j1_axis_y, z0 = arm.j1_axis_z;
  double gamma, w2, w3_cad, anchor[2], j1_value;
  if (!has_j1) {
    double depth = y - y0, across = z - z0;
    double rho = py_hypot(depth, across), angle = py_atan2(across, depth);
    auto residual = [&](double a, ResidualState& st) -> double {
      wrist_for(a, psi, theta, family, tilt, belt, dot_fused, st.gamma, st.w2, st.w3);
      V3 off = wrist_offset(arm, st.gamma, st.w2, st.w3, theta, nullptr);
      for (int i = 0; i < 3; i++) st.offset[i] = off.v[i];
      st.dd = (arm.w1_depth + off.v[2]) - z0;
      st.y_arm2 = rho * rho - st.dd * st.dd;
      st.y_arm = std::sqrt(py_max(st.y_arm2, 0.0));
      if (shoulder != 1) {
        st.y_arm = -st.y_arm;
        return std::remainder(angle - py_atan2(st.dd, st.y_arm) - a, kTau);
      }
      return angle - py_atan2(st.dd, st.y_arm) - a;
    };
    ResidualState st;
    double a0 = shoulder == 1 ? angle : std::remainder(angle + kPi, kTau);
    double f0 = residual(a0, st);
    double a1 = a0 + f0;
    for (int it = 0; it < iterations; it++) {
      double f1 = residual(a1, st);
      if (std::fabs(f1) < 1e-13) break;
      double den = f1 - f0;
      double a2 = std::fabs(den) > 1e-15 ? a1 - f1 * (a1 - a0) / den : a1 + f1;
      a0 = a1;
      f0 = f1;
      a1 = a2;
    }
    j1_value = shoulder == 1 ? a1 : std::remainder(a1, kTau);
    residual(j1_value, st);
    if (st.y_arm2 <= 0.0) {
      out[1] = 1.0;
      out[2] = std::fabs(st.dd) - rho;
      return;
    }
    gamma = st.gamma;
    w2 = st.w2;
    w3_cad = st.w3;
    anchor[0] = x - st.offset[0];
    anchor[1] = y0 + st.y_arm - st.offset[1];
  } else {
    j1_value = j1;
    wrist_for(j1_value, psi, theta, family, tilt, belt, dot_fused, gamma, w2, w3_cad);
    V3 off = wrist_offset(arm, gamma, w2, w3_cad, theta, nullptr);
    double target[3] = {x, y, z};
    V3 ta = arm_to_world(arm, target, -j1_value);
    anchor[0] = ta.v[0] - off.v[0];
    anchor[1] = ta.v[1] - off.v[1];
  }
  double pose[4];
  int why;
  double miss;
  if (!five_bar_at(arm, anchor[0], anchor[1], elbow, pose, why, miss)) {
    out[1] = why;
    out[2] = miss;
    return;
  }
  double j2 = pose[0], j3 = pose[1], c1 = pose[2], c2 = pose[3];
  double w1 = std::remainder(gamma + (j2 + j3), kTau);
  double w3 = std::remainder(w3_cad - mount, kTau);
  double wv[3] = {w1, w2, w3};
  double fk_out[kFkSize];
  fk(arm, dot_fused, j1_value, anchor[0], anchor[1], j2, j3, wv, theta, mount, fk_out);
  double row[kSolutionSize] = {1.0, 0.0, 0.0, j1_value, anchor[0], anchor[1], j2, j3, c1, c2, j2, c1, w1, w2, w3, gamma, psi,
                               theta, fk_out[0], fk_out[1], fk_out[2], fold_margin(arm, j2, j3, c1), tilt,
                               static_cast<double>(family), static_cast<double>(elbow), static_cast<double>(shoulder)};
  for (int i = 0; i < kSolutionSize; i++) out[i] = row[i];
}

}  // namespace five_bar_pan
}  // namespace robot_reach
