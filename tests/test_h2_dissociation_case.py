"""examples/h2_dissociation_nasa9.yaml: H2 <=> 2 H in He with ordinary species and NASA-9 data.

No H2-specific code: He, H2 and H are plain species under use-nasa9-cp, and the reaction is one gas
reaction with an antoine Kp. Checks against data/nasa9.dat: the TP equilibrium meets the NASA-9
ln Kp to the fit error (1e-2 on 1500-6000 K), and each species' u is the absolute NASA-9 h - RT.
"""
import pathlib
import re

import numpy as np
import torch
from kintera import ThermoOptions, ThermoX, ThermoY, constants

torch.set_default_dtype(torch.float64)
ROOT = pathlib.Path(__file__).resolve().parents[1]
CARD = str(ROOT / "examples" / "h2_dissociation_nasa9.yaml")
R, P0 = constants.Rgas, 1.0e5


def nasa9(name, T, kind):
    lines = (ROOT / "data" / "nasa9.dat").read_text().splitlines()
    i = [l.strip() for l in lines].index(name)
    v = np.array([float(x) for x in re.findall(r"-?\d\.\d+E[+-]\d+", " ".join(lines[i + 1:i + 5]))])
    a = np.where((T >= 1000.)[:, None], v[10:20], v[:10]).T  # a0..a6, 0, b1, b2
    if kind == "h":  # h/R [K]
        return (-a[0] / T + a[1] * np.log(T) + a[2] * T + a[3] * T**2 / 2 + a[4] * T**3 / 3
                + a[5] * T**4 / 4 + a[6] * T**5 / 5 + a[8])
    return (-a[0] / (2 * T**2) - a[1] / T + a[2] * np.log(T) + a[3] * T + a[4] * T**2 / 2
            + a[5] * T**3 / 3 + a[6] * T**4 / 4 + a[9])


def test_equilibrium_and_energy():
    T = np.linspace(1500., 6000., 46)
    g = {n: nasa9(n, T, "h") / T - nasa9(n, T, "s") for n in ("H", "H2")}
    lnKd = -(2 * g["H"] - g["H2"]) + np.log(P0)  # p_H^2 / p_H2 [Pa]
    tx = ThermoX(ThermoOptions.from_yaml(CARD))
    Tt, P = torch.tensor(T), torch.full((46,), 1e5)
    x = torch.tensor([[.1, .9, 0.]] * 46)
    tx.forward(Tt, P, x)
    res = (2 * torch.log(x[:, 2] * P) - torch.log(x[:, 1] * P)).numpy() - lnKd
    assert np.abs(res).max() <= 1e-2
    assert np.allclose((x[:, 0] / (2 * x[:, 1] + x[:, 2])).numpy(), .1 / 1.8, rtol=1e-12)

    th = ThermoY(ThermoOptions.from_yaml(CARD))
    inv_mu = th.buffer("inv_mu")
    for j, name in enumerate(["He", "H2", "H"]):  # one mole of species j per m^3
        V = torch.zeros(46, 3)
        V[:, j] = 1. / inv_mu[j]
        U = th.compute("VT->U", [V, Tt]).numpy()
        np.testing.assert_allclose(U, (nasa9(name, T, "h") - T) * R, rtol=1e-10)
