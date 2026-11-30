"""NASA-9 reference for H2/H/He from kintera's data/nasa9.dat (workspace helper, numpy only)."""
import os, re, numpy as np
R = 8.31446261815324; P0 = 1e5
DAT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "nasa9.dat")
def coeffs(name):
    L = open(DAT).read().splitlines(); i = [l.strip() for l in L].index(name)
    v = [float(x) for x in re.findall(r"-?\d\.\d+E[+-]\d+", " ".join(L[i+1:i+5]))]
    return np.array(v[:10]), np.array(v[10:20])  # a0..a6, 0, b1, b2
def hR(name, T):  # h/R [K], absolute
    lo, hi = coeffs(name); T = np.asarray(T, float); a = np.where((T >= 1000.)[..., None], hi, lo)
    return (-a[...,0]/T + a[...,1]*np.log(T) + a[...,2]*T + a[...,3]*T**2/2 + a[...,4]*T**3/3
            + a[...,5]*T**4/4 + a[...,6]*T**5/5 + a[...,8])
def cpR(name, T):
    lo, hi = coeffs(name); T = np.asarray(T, float); a = np.where((T >= 1000.)[..., None], hi, lo)
    return a[...,0]/T**2 + a[...,1]/T + a[...,2] + a[...,3]*T + a[...,4]*T**2 + a[...,5]*T**3 + a[...,6]*T**4
def sR(name, T):
    lo, hi = coeffs(name); T = np.asarray(T, float); a = np.where((T >= 1000.)[..., None], hi, lo)
    return (-a[...,0]/(2*T**2) - a[...,1]/T + a[...,2]*np.log(T) + a[...,3]*T + a[...,4]*T**2/2
            + a[...,5]*T**3/3 + a[...,6]*T**4/4 + a[...,9])
def lnKd(T):  # ln Kp [Pa] of H2 <=> 2 H: p_H^2 / p_H2
    g = lambda n: hR(n, T)/T - sR(n, T)
    return -(2*g("H") - g("H2")) + np.log(P0)
