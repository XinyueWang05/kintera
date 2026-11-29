#pragma once

// C/C++
#include <cmath>
#include <limits>

// base
#include <configure.h>

// kintera
#include <kintera/constants.h>

namespace kintera {

// NASA-9 u/R and cv/R of the UV and VU->T solvers (use-nasa9-cp). One FP64
// buffer per thermo table: nsp rows {low a0..a8, high a0..a8, Tmid} (Tmid 0:
// constant cv), then per species kN9Cells cells of 1 K on [kN9TabLo, kN9TabLo +
// kN9Cells] K, each {g(Ta), g(Tb), g'(Ta), g'(Tb)} with g = h/R - T and g' =
// cp/R - 1 from the range that holds the cell's midpoint (Tmid 1000 K is a
// node, so no cell straddles the switch). Between the nodes g is the cubic
// Hermite and g' its derivative, so a Newton step on it is exact; outside the
// table the polynomial is used.
constexpr double kN9TabLo = 200.;
constexpr int kN9Cells = 5800;  // up to 6000 K
constexpr int kN9Row = 19;
//! the NASA-9 fit range: data/nasa9.dat keeps two 9-coefficient ranges
//! (low, high) per species, and the high one ends at 6000 K; outside
//! [kN9TabLo, kN9TabHi] cp is held at its value at the nearer end
constexpr double kN9TabHi = kN9TabLo + kN9Cells;

//! g = h/R - T and g' = cp/R - 1 from the NASA-9 polynomial of row `a`
DISPATCH_MACRO inline void nasa9_poly(double const* row, double t, double* g,
                                      double* dg) {
  double const* a = t < row[18] ? row : row + 9;
  *g = -a[0] / t + a[1] * log(t) + a[7] - t +
       t * (a[2] +
            t * (a[3] / 2 + t * (a[4] / 3 + t * (a[5] / 4 + t * a[6] / 5))));
  *dg = a[0] / (t * t) + a[1] / t + a[2] - 1 +
        t * (a[3] + t * (a[4] + t * (a[5] + t * a[6])));
}

//! species i of the buffer `n9` (nsp species): g and g' at t; false: none
DISPATCH_MACRO inline bool nasa9_eval(double const* n9, int nsp, int i,
                                      double t, double* g, double* dg) {
  double const* row = n9 + kN9Row * i;
  if (row[18] <= 0.) return false;
  double s = t - kN9TabLo;
  if (!(s >= 0. && s < kN9Cells)) {  // outside the table (or NaN)
    // outside the fit range cp stays at its end value: h linear, g' constant
    double tc = t < kN9TabLo ? kN9TabLo : (t > kN9TabHi ? kN9TabHi : t);
    nasa9_poly(row, tc, g, dg);
    *g += *dg * (t - tc);
    return true;
  }
  int k = static_cast<int>(s);
  double const* c =
      n9 + kN9Row * nsp + 4 * (static_cast<long>(i) * kN9Cells + k);
  double x = s - k, x2 = x * x, x3 = x2 * x;
  *g = c[0] * (2 * x3 - 3 * x2 + 1) + c[1] * (3 * x2 - 2 * x3) +
       c[2] * (x3 - 2 * x2 + x) + c[3] * (x3 - x2);
  *dg = (c[0] - c[1]) * (6 * x2 - 6 * x) + c[2] * (3 * x2 - 4 * x + 1) +
        c[3] * (3 * x2 - 2 * x);
  return true;
}

//! VU->T of one cell on the NASA-9 energy: u_i/R = lin[i] + lin[ns + i] T +
//! g_i(T) (g only for NASA-9 species), U [J/m^3], conc [mol/m^3]. Newton from
//! the constant-cv guess lin[2ns..4ns) {uref_R, cref_R}; a step that would
//! leave T > 0 halves T instead. Returns the iterations, or -max_iter if the
//! step did not fall below 1e-12 T (64 eps in float).
template <typename T>
DISPATCH_MACRO int nasa9_intEng_to_temp(T* temp, T const* conc, T intEng,
                                        int nsp, T const* lin,
                                        double const* n9, int max_iter) {
  T ur = intEng / constants::Rgas, u0 = 0, c0 = 0;
  for (int i = 0; i < nsp; ++i) {
    u0 += conc[i] * lin[2 * nsp + i];
    c0 += conc[i] * lin[3 * nsp + i];
  }
  T t = (ur - u0) / c0;
  if (!(t > 0)) t = 300;
  T eps = std::numeric_limits<T>::epsilon();
  T rtol = 64 * eps > T(1e-12) ? 64 * eps : T(1e-12);
  for (int it = 1; it <= max_iter; ++it) {
    T f = -ur, df = 0;
    for (int i = 0; i < nsp; ++i) {
      double g = 0., dg = 0.;
      nasa9_eval(n9, nsp, i, t, &g, &dg);
      f += conc[i] * (lin[i] + lin[nsp + i] * t + g);
      df += conc[i] * (lin[nsp + i] + dg);
    }
    T next = t - f / df;
    if (!(next > 0)) next = t / 2;
    bool done = fabs(next - t) <= rtol * next;
    t = next;
    if (done) {
      *temp = t;
      return it;
    }
  }
  *temp = t;
  return -max_iter;
}

}  // namespace kintera
