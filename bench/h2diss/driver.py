#!/usr/bin/env python3
"""H2 <=> 2H: generic kintera (explicit He/H2/H, h2h_he.yaml) vs the fused fork (lumped species).

usage: driver.py {generic|fork|forkfused} DEVICE OUT.npz [--time] [--reps 10]

States (the same for both builds): 18000 hot cells, T on 1500-6000 K (120 linear) x c on 1e-2-1e4
(150 log), and 2000 cold cells, T on 200-1000 K (40) x c (50 log). Here c [mol/m^3] is the lumped
species' molar density, with nH = 1.6667 mol H and nHe = 0.16667 mol He per lumped mole, so
rho = c * mu_lumped [kg/m^3]. Each build reports, at (T, rho):
  P [Pa]; U [J/m^3]; cv [J/(m^3 K)]; S [J/(m^3 K)];
  T from VU->T at that build's own U(T, rho); T from PV->T at its own P(T, rho).
fork: compute() on the lumped card (speciation inside every call).
generic: the equilibrium composition at (T, rho) from ThermoX (TP equilibrium) with a secant on ln P
  that conserves He (P = nHe c R T / x_He); then ThermoY VT->P, VT->U, VT->cv (frozen) and PVT->S
  at that composition. Equilibrium cv by a centred difference of U along the equilibrium
  (T +/- 1e-4 T, fixed rho). VU->T: ThermoY.forward (UV equilibrium) then VU->T; PV->T: a secant
  on T over ThermoX conserving He at the given P and rho.
"""
import argparse, json, math, os, statistics, sys, time
import numpy as np
import torch
import kintera
from kintera import ThermoOptions, ThermoX, ThermoY

torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
NH, NHE = 1.6667, 0.16667
R = kintera.constants.Rgas


def states():
    Th, ch = np.meshgrid(np.linspace(1500., 6000., 120), np.logspace(-2, 4, 150), indexing="ij")
    Tc, cc = np.meshgrid(np.linspace(200., 1000., 40), np.logspace(-2, 4, 50), indexing="ij")
    return np.concatenate([Th.ravel(), Tc.ravel()]), np.concatenate([ch.ravel(), cc.ravel()])


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, dev, reps, warm=2):
    for _ in range(warm):
        fn()
    sync(dev)
    ts = []
    for _ in range(reps):
        sync(dev); t0 = time.perf_counter(); fn(); sync(dev); ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


class Fork:
    def __init__(self, dev, fused):
        card = os.path.join(HERE, "lumped_fused.yaml" if fused else "lumped.yaml")
        self.th = ThermoY(ThermoOptions.from_yaml(card)); self.th.to(dev); self.dev = dev
        self.mu = kintera.species_weights()[0]

    def setup(self, T, c):
        self.T, self.c = T, c
        self.V = self.th.compute("DY->V", (c * self.mu, torch.zeros(0, T.numel(), device=self.dev)))

    def P(self): return self.th.compute("VT->P", (self.V, self.T))
    def U(self): return self.th.compute("VT->U", (self.V, self.T))
    def cv(self): return self.th.compute("VT->cv", (self.V, self.T))
    def S(self, P): return self.th.compute("PVT->S", (P, self.V, self.T))
    def VU(self, U): return self.th.compute("VU->T", (self.V, U))
    def PV(self, P): return self.th.compute("PV->T", (P, self.V))

    def cold(self):  # forget the fused warm-start seeds, if any
        for k in ("warm_vu", "warm_pv"):
            try:
                self.th.buffer(k).fill_(float("nan"))
            except Exception:
                pass


class Generic:
    def __init__(self, dev):
        card = os.path.join(HERE, os.environ.get("KCARD", "h2h_he.yaml"))
        ops = [ThermoOptions.from_yaml(card) for _ in range(2)]
        if os.environ.get("KFTOL"):  # solver tolerance study (default: the options' own)
            for op in ops:
                op.ftol(float(os.environ["KFTOL"]))
        self.th = ThermoY(ops[0]); self.th.to(dev)
        self.tx = ThermoX(ops[1]); self.tx.to(dev)
        self.dev = dev
        self.mu_sp = 1. / self.th.buffer("inv_mu")  # kg/mol: He, H2, H
        self.mu = NH * self.mu_sp[2] + NHE * self.mu_sp[0]

    def x_cold(self, n):
        x = torch.zeros(n, 3, device=self.dev)
        x[:, 0] = NHE / (NHE + NH / 2); x[:, 1] = 1 - x[:, 0]
        return x

    def tp(self, T, P, x):
        d = torch.zeros(T.numel(), 1, device=self.dev)
        self.tx.forward(T, P, x, False, d)
        return d

    def equil_TV(self, T, c, iters=40):
        """x and P at (T, rho): secant on ln P of r = ln P - ln(nHe c R T / x_He)."""
        x = self.x_cold(T.numel()); bad = torch.zeros_like(T, dtype=torch.bool)
        lp0 = torch.log((NH / 2 + NHE) * c * R * T)
        bad |= (self.tp(T, lp0.exp(), x) < 0).squeeze(-1)
        r0 = lp0 - torch.log(NHE * c * R * T / x[:, 0])
        lp1 = lp0 - r0
        for _ in range(iters):
            bad |= (self.tp(T, lp1.exp(), x) < 0).squeeze(-1)
            r1 = lp1 - torch.log(NHE * c * R * T / x[:, 0])
            if r1.abs().max().item() < 1e-14:
                break
            den = r1 - r0
            lp2 = torch.where(den != 0, lp1 - r1 * (lp1 - lp0) / den, lp1)
            lp0, r0, lp1 = lp1, r1, lp2
        self.tp(T, lp1.exp(), x)
        r1 = lp1 - torch.log(NHE * c * R * T / x[:, 0])
        return x, lp1.exp(), bad | ~(r1.abs() < 1e-10)

    def ivol(self, T, P, x):
        return x * (P / (R * T)).unsqueeze(-1) * self.mu_sp  # kg/m^3 per species

    def setup(self, T, c):
        self.T, self.c = T, c
        self.x, self.Pe, self.bad_tv = self.equil_TV(T, c)
        self.V = self.ivol(T, self.Pe, self.x)

    def P(self): return self.th.compute("VT->P", (self.V, self.T))
    def U(self): return self.th.compute("VT->U", (self.V, self.T))
    def cv(self): return self.th.compute("VT->cv", (self.V, self.T))
    def S(self, P): return self.th.compute("PVT->S", (P, self.V, self.T))

    def U_at(self, T):
        x, P, _ = self.equil_TV(T, self.c)
        return self.th.compute("VT->U", (self.ivol(T, P, x), T))

    def cv_eq(self):
        dT = 1e-4 * self.T
        return (self.U_at(self.T + dT) - self.U_at(self.T - dT)) / (2 * dT)

    def y_cold(self):
        rho = self.c * self.mu
        y = torch.zeros(2, self.T.numel(), device=self.dev)
        y[0] = NH * self.c * self.mu_sp[2] / rho  # all H as H2
        return rho, y

    def VU(self, U, y0=None):
        rho, y = self.y_cold()
        if y0 is not None:
            y = y0.clone()
        d = torch.zeros(self.T.numel(), 1, device=self.dev)
        self.th.forward(rho, U, y, False, d)
        T = self.th.compute("VU->T", (self.th.compute("DY->V", (rho, y)), U))
        return T, d.squeeze(-1) < 0

    def y_eq(self, V=None):
        rho = self.c * self.mu
        return ((self.V if V is None else V)[:, 1:] / rho.unsqueeze(-1)).T.contiguous()

    def y_near(self, f=1.02):  # the equilibrium composition at f T, same rho (a hydro-step warm start)
        x, P, _ = self.equil_TV(f * self.T, self.c)
        return self.y_eq(self.ivol(f * self.T, P, x))

    def PV(self, P, iters=60, tol=1e-6, x0=None, T0=None):
        """T at (P, rho): secant on T of r = ln(x_He P / (R T)) - ln(nHe c), He conserved.
        Plan A: stop when max|r| < tol, with tol at the TP solver's noise floor (|r| floors at ~3e-7 with
        the default ftol; the old 1e-14 stop never triggered and ran all `iters`), and warm-start from a
        previous composition x0 and temperature T0 when given (cold: all H as H2, ideal-gas T)."""
        c = self.c; bad = torch.zeros_like(c, dtype=torch.bool)
        x = self.x_cold(c.numel()) if x0 is None else x0.clone()
        T0 = P / (R * c * (NH / 2 + NHE)) if T0 is None else T0.clone()
        bad |= (self.tp(T0, P, x) < 0).squeeze(-1); calls = 1
        r0 = torch.log(x[:, 0] * P / (R * T0)) - math.log(NHE) - torch.log(c)
        T1 = x[:, 0] * P / (R * NHE * c)
        for _ in range(iters):
            bad |= (self.tp(T1, P, x) < 0).squeeze(-1); calls += 1
            r1 = torch.log(x[:, 0] * P / (R * T1)) - math.log(NHE) - torch.log(c)
            if (r1.abs().max().item() < tol):
                break
            den = r1 - r0
            T2 = torch.where(den != 0, T1 - r1 * (T1 - T0) / den, T1)
            T0, r0, T1 = T1, r1, T2
        self.pv_x, self.pv_calls = x, calls
        return T1, bad

    def PV_frozen(self, P):
        return self.th.compute("PV->T", (P, self.V))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind"); ap.add_argument("device"); ap.add_argument("out")
    ap.add_argument("--time", action="store_true"); ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    dev = torch.device(a.device)
    if a.time and dev.type == "cpu":
        torch.set_num_threads(1)  # one core (the caller pins it with taskset)
    T_np, c_np = states()
    T = torch.tensor(T_np, device=dev); c = torch.tensor(c_np, device=dev)
    m = Generic(dev) if a.kind == "generic" else Fork(dev, a.kind == "forkfused")
    t0 = time.perf_counter(); m.setup(T, c); sync(dev); t_setup = time.perf_counter() - t0
    P, U, cv = m.P(), m.U(), m.cv(); S = m.S(P)
    res = dict(T=T, c=c, P=P, U=U, cv=cv, S=S)
    if a.kind == "generic":
        res["x"] = m.x; res["bad_tv"] = m.bad_tv; res["cv_eq"] = m.cv_eq()
        Tvu, bad_vu = m.VU(U)
        Tref, _ = m.PV(P, tol=1e-14); xref = m.pv_x.clone()
        Tpv, bad_pv = m.PV(P); xa = m.pv_x.clone()
        xw, _, _ = m.equil_TV(1.02 * T, c); Tpw, bad_pw = m.PV(P, x0=xw, T0=1.02 * T); xw2 = m.pv_x.clone()
        res.update(T_pv_ref=Tref, T_pv_warm=Tpw, bad_pv_warm=bad_pw)
        for nm, Ta, xx in [("A cold", Tpv, xa), ("A warm", Tpw, xw2)]:
            print(f"PV {nm} vs 1e-14 driver: max |dT| {(Ta - Tref).abs().max().item():.3e} K, max rel {((Ta - Tref).abs() / Tref).max().item():.2e}, max |dx| {(xx - xref).abs().max().item():.3e}")
        res.update(T_vu=Tvu, bad_vu=bad_vu, T_pv=Tpv, bad_pv=bad_pv, T_pv_frozen=m.PV_frozen(P))
        res["T_vu_warm"] = m.VU(U, m.y_eq())[0]
        res["T_vu_near"], res["bad_vu_near"] = m.VU(U, m.y_near())
    else:
        m.cold(); res["T_vu"] = m.VU(U); m.cold(); res["T_pv"] = m.PV(P)
    np.savez(a.out, **{k: v.detach().cpu().numpy() for k, v in res.items()})
    print("saved", a.out, "setup %.3f s" % t_setup)
    if not a.time:
        return
    tm = {"threads": torch.get_num_threads(), "device": a.device, "N": T.numel()}
    tm["P"] = timed(m.P, dev, a.reps); tm["U"] = timed(m.U, dev, a.reps)
    tm["cv"] = timed(m.cv, dev, a.reps); tm["S"] = timed(lambda: m.S(P), dev, a.reps)
    if a.kind == "generic":
        tm["TV_equilibrium"] = timed(lambda: m.equil_TV(T, c), dev, a.reps)
        tm["VU_cold"] = timed(lambda: m.VU(U), dev, a.reps)
        ye = m.y_eq(); tm["VU_warm"] = timed(lambda: m.VU(U, ye), dev, a.reps)
        yn = m.y_near(); tm["VU_near"] = timed(lambda: m.VU(U, yn), dev, a.reps)
        V = m.V; tm["VU_frozen"] = timed(lambda: m.th.compute("VU->T", (V, U)), dev, a.reps)
        tm["PV_eq_ref_1e-14"] = timed(lambda: m.PV(P, tol=1e-14), dev, a.reps); tm["calls_ref"] = m.pv_calls
        tm["PV_eq_A_cold"] = timed(lambda: m.PV(P), dev, a.reps); tm["calls_A_cold"] = m.pv_calls
        xw, _, _ = m.equil_TV(1.02 * T, c); Tw = 1.02 * T  # previous state: equilibrium at 1.02 T, same rho
        tm["PV_eq_A_warm"] = timed(lambda: m.PV(P, x0=xw, T0=Tw), dev, a.reps); tm["calls_A_warm"] = m.pv_calls
        tm["PV_frozen"] = timed(lambda: m.PV_frozen(P), dev, a.reps)
    else:
        def cold(f):
            def g():
                m.cold(); f()
            return g
        tm["VU_cold"] = timed(cold(lambda: m.VU(U)), dev, a.reps)
        tm["VU_warm"] = timed(lambda: m.VU(U), dev, a.reps)
        tm["PV_cold"] = timed(cold(lambda: m.PV(P)), dev, a.reps)
        tm["PV_warm"] = timed(lambda: m.PV(P), dev, a.reps)
    print("TIMING " + json.dumps(tm))
    with open(a.out.replace(".npz", "_time.json"), "w") as f:
        json.dump(tm, f, indent=1)


if __name__ == "__main__":
    main()
