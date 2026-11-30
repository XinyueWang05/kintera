#!/usr/bin/env python3
"""Compare driver.py outputs: generic vs fork, each against a numpy NASA-9 oracle.
usage: compare.py GENERIC.npz FORK.npz [FORKFUSED.npz]"""
import sys
import numpy as np
from n9ref import hR, sR, lnKd, R, P0

NH, NHE = 1.6667, 0.16667
A, B, C = -16.5081225212, -24645.6495176250, 39.2167379510  # h2h_he.yaml antoine (H2 <=> 2 H)
lnKd_fit = lambda T: -(np.log(1e5) + (A - B / (T + C)) * np.log(10))


def oracle(T, c, lnK):
    Kc = np.exp(lnK(T)) / (R * T)
    nHc = NH * c
    H = 2 * nHc / (1 + np.sqrt(1 + 8 * nHc / Kc))
    n = {"H": H, "H2": (nHc - H) / 2, "He": NHE * c}
    P = sum(n.values()) * R * T
    U = R * sum(v * (hR(k, T) - T) for k, v in n.items())
    S = R * sum(v * (sR(k, T) - np.log(v * R * T / P0)) for k, v in n.items())
    cvf = R * sum(v * (cpR_(k, T) - 1) for k, v in n.items())
    return dict(P=P, U=U, S=S, cv_frozen=cvf, xH=H / sum(n.values()))


def cpR_(k, T):
    from n9ref import cpR
    return cpR(k, T)


def cv_eq(T, c, lnK):
    d = 1e-4 * T
    return (oracle(T + d, c, lnK)["U"] - oracle(T - d, c, lnK)["U"]) / (2 * d)


def rel(a, b, den=None):
    return np.abs(a - b) / (np.abs(b) if den is None else den)


g = dict(np.load(sys.argv[1])); f = dict(np.load(sys.argv[2]))
T, c = f["T"], f["c"]
assert np.array_equal(T, g["T"]) and np.array_equal(c, g["c"])
hot, cold = T >= 1500, T < 1500
ex, fit = oracle(T, c, lnKd), oracle(T, c, lnKd_fit)
cvx, cvfit = cv_eq(T, c, lnKd), cv_eq(T, c, lnKd_fit)
U300 = oracle(np.full_like(T, 300.), c, lnKd)["U"]  # fork U is referenced to 0 at 300 K, same c
fU = f["U"] + U300
uden = np.maximum(np.abs(ex["U"]), c * R * T)  # U ~ 0 near the NASA-9 zero: scale by c R T


def mx(a, m=None):
    a = a if m is None else a[m]
    return "%.2e" % np.nanmax(a)


def line(name, gv, fv, gfit, gex, fex, den=None):
    print("%-14s G vs F all %s hot %s cold %s | G vs oracle(fit) %s | oracle fit vs exact %s | F vs oracle(exact) %s"
          % (name, mx(rel(gv, fv, den)), mx(rel(gv, fv, den), hot), mx(rel(gv, fv, den), cold),
             mx(rel(gv, gfit, den)), mx(rel(gfit, gex, den)), mx(rel(fv, fex, den))))


print("N=%d hot=%d cold=%d" % (T.size, hot.sum(), cold.sum()))
line("P", g["P"], f["P"], fit["P"], ex["P"], ex["P"])
line("U (F aligned)", g["U"], fU, fit["U"], ex["U"], ex["U"], uden)
line("S", g["S"], f["S"], fit["S"], ex["S"], ex["S"])
line("cv eq (G FD)", g["cv_eq"], f["cv"], cvfit, cvx, cvx)
print("cv frozen G vs F (equilibrium): max rel %s hot, %s cold; max cv_eq/cv_frozen (oracle) %.2f"
      % (mx(rel(g["cv"], f["cv"]), hot), mx(rel(g["cv"], f["cv"]), cold), np.max(cvx / ex["cv_frozen"])))
print("G cv frozen vs oracle frozen(fit) %s" % mx(rel(g["cv"], fit["cv_frozen"])))
print("x_H: oracle fit vs exact max rel (x_H > 1e-6) %s; max |x_H fit - x_H exact| %.2e"
      % (mx(rel(fit["xH"], ex["xH"]), ex["xH"] > 1e-6), np.max(np.abs(fit["xH"] - ex["xH"]))))
print("U reference offset (generic absolute - fork): per lumped mole %.4f J/mol (c-independent: %s)"
      % ((U300 / c)[0], np.ptp(U300 / c) < 1e-9 * np.abs(U300 / c).max()))
for nm, m in [("generic", g), ("fork", f)] + ([("forkfused", dict(np.load(sys.argv[3])))] if len(sys.argv) > 3 else []):
    vu, pv = rel(m["T_vu"], T), rel(m["T_pv"], T)
    fails = {k: int((~np.isfinite(m[k])).sum()) for k in ("P", "U", "cv", "S")}
    bad = lambda e, extra=None: int(((~np.isfinite(e)) | (e > 1e-6) | (extra if extra is not None else False)).sum())
    print("%-9s T_VU max rel %s (fails %d)  T_PV max rel %s (fails %d)  nonfinite %s"
          % (nm, mx(vu), bad(vu, m.get("bad_vu")), mx(pv), bad(pv, m.get("bad_pv")), fails))
    if nm == "generic":
        en = rel(m["T_vu_near"], T)
        print("          TV-equilibrium failed %d; T_VU warm(exact y) max rel %s; T_VU near(y at 1.02 T) max rel %s fails %d; PV frozen max rel %s"
              % (int(m["bad_tv"].sum()), mx(rel(m["T_vu_warm"], T)), mx(en), bad(en, m["bad_vu_near"]), mx(rel(m["T_pv_frozen"], T))))
