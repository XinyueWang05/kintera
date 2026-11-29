"""ThermoY.forward reaches the UV equilibrium from a cold start far from it.

examples/h2_dissociation_nasa9.yaml, cells in TP equilibrium on 2600-6000 K x 1e3-1e8 Pa, restarted
with all H in H2. The frozen-composition guess then lies far above the 6000 K end of the NASA-9 fits,
where the extrapolated H2 polynomial gave cv < 0 and the solver stalled or went to T <= 0. Now cp is
held at its end value outside 200-6000 K, and a step the energy cannot pay for is halved, so every
cell converges to the equilibrium T and composition; cv is positive and continuous across 6000 K.
"""
import pathlib

import torch
from kintera import ThermoOptions, ThermoX, ThermoY, constants

torch.set_default_dtype(torch.float64)
CARD = str(pathlib.Path(__file__).resolve().parents[1] / "examples" / "h2_dissociation_nasa9.yaml")


def test_cold_start_converges():
    T, P = torch.meshgrid(torch.linspace(2600., 6000., 18), torch.logspace(3., 8., 21), indexing="ij")
    T, P = T.reshape(-1), P.reshape(-1)
    x = torch.tensor([[.1, .9, 0.]]).repeat(T.numel(), 1)
    ThermoX(ThermoOptions.from_yaml(CARD)).forward(T, P, x)
    th = ThermoY(ThermoOptions.from_yaml(CARD))
    mu = 1. / th.buffer("inv_mu")
    V = x * (P / (constants.Rgas * T)).unsqueeze(-1) * mu  # kg/m^3 per species
    rho, U = V.sum(-1), th.compute("VT->U", [V, T])
    y = torch.zeros(2, T.numel())
    y[0] = (V[:, 1] + V[:, 2]) / rho  # all H as H2
    d = torch.zeros(T.numel(), 1)
    th.forward(rho, U, y, False, d)
    Tout = th.compute("VU->T", [th.compute("DY->V", [rho, y]), U])
    assert int((d < 0).sum()) == 0
    assert ((Tout - T).abs() / T).max().item() <= 1e-6
    assert (y[1] - V[:, 2] / rho).abs().max().item() <= 1e-6


def test_cv_beyond_the_fit_range():
    th = ThermoY(ThermoOptions.from_yaml(CARD))
    Tt = torch.tensor([5999.999, 6000., 6000.001, 8000., 12000., 20000.])
    V = torch.zeros(6, 3)
    V[:, 1] = 1. / th.buffer("inv_mu")[1]  # one mole of H2 per m^3
    cv = th.compute("VT->cv", [V, Tt])
    assert (cv > 0).all()
    assert (cv[1:] - cv[1]).abs().max().item() == 0.  # constant cp past 6000 K
    assert abs(cv[0] / cv[1] - 1) < 1e-6
