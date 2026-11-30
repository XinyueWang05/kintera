import numpy as np, sys
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from n9ref import *
cv = {"He": 1.5, "H2": 2.5, "H": 1.5}
for n in cv:
    print(n, "u0_R=%.10f s0_R=%.10f" % (hR(n, 300.) - 300. - 300.*cv[n], sR(n, 300.) - (cv[n]+1)*np.log(300.)))
T = np.linspace(1500., 6000., 4501); y = -lnKd(T)          # ln K of H2 <=> 2 H as written: p_H2 / p_H^2
M = np.stack([np.ones_like(T), 1/T, np.log(T)], 1); c = np.linalg.lstsq(M, y, rcond=None)[0]
T3 = 3000.; beta = -c[1]/T3; gamma = -c[2]; lnP3 = c[0] - beta - gamma*np.log(T3)
ideal = lambda T: lnP3 + beta*(1 - T3/T) - gamma*np.log(T/T3)
from scipy.optimize import least_squares
f = lambda p: np.log(1e5) + (p[0] - p[1]/(T + p[2]))*np.log(10) - y
a = least_squares(f, [-6.5, -24602., 37.]).x
ant = lambda T: np.log(1e5) + (a[0] - a[1]/(T + a[2]))*np.log(10)
for nm, fn in [("ideal", ideal), ("antoine", ant)]:
    for lo, hi in [(1500, 6000), (1000, 1500), (300, 1000)]:
        TT = np.linspace(lo, hi, 2001); print(nm, lo, hi, "max|dlnK| = %.3e" % np.abs(fn(TT) + lnKd(TT)).max())
print("ideal T3=%.1f P3=%.10e beta=%.10f gamma=%.10f" % (T3, np.exp(lnP3), beta, gamma))
print("antoine A=%.10f B=%.10f C=%.10f" % tuple(a))
