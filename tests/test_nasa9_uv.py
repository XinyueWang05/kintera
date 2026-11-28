"""equilibrate_uv runs on the NASA-9 u(T), cv(T) under use-nasa9-cp (T388 commit 2).

Before, the UV solver ran on the constant-cv energy while VU->T inverted the NASA-9 energy
(eval_intEng_R), so the returned state was not an equilibrium: on the H2/H/He card of
test_gas_only_reaction.py the ln Kp residual reached about 2. Now the NASA-9 rows and energy offsets
are built with the thermo table, and the solver's energy matches eval_intEng_R at every T: no failed
cell, U recovered from VT->U at the returned T, mass action to 1e-5 in ln Kp, H atoms conserved.
"""
import math

import pytest
import torch
from kintera import ThermoOptions, ThermoY, constants

A, B, C = 6.5003, 24602.2, 37.0
CARD = f"""reference-state: {{Tref: 0., Pref: 1.e5, use-nasa9-cp: %s}}
species:
  - {{name: He, phase: gas, composition: {{He: 1}}, cv_R: 1.5}}
  - {{name: H2, phase: gas, composition: {{H: 2}}, cv_R: 2.5}}
  - {{name: H, phase: gas, composition: {{H: 1}}, cv_R: 1.5, u0_R: 28324.3}}
reactions:
  - {{equation: 2 H <=> H2, type: nucleation,
      rate-constant: {{formula: antoine, A: {A}, B: {B}, C: {C}}}}}
"""
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def log_kp(temp):  # ln Kp [Pa]
    return math.log(1e5) + (A - B / (temp + C)) * math.log(10.)


@pytest.mark.parametrize("device", DEVICES)
def test_uv_equilibrium_on_nasa9_energy(tmp_path, device):
    dev, R = torch.device(device), constants.Rgas
    th = {}
    for flag in ("false", "true"):
        (path := tmp_path / f"h2diss-{flag}.yaml").write_text(CARD % flag)
        th[flag] = ThermoY(ThermoOptions.from_yaml(str(path)))
        th[flag].to(dev)
    n9 = th["true"]
    inv_mu = n9.buffer("inv_mu")
    T0, P0 = torch.meshgrid(torch.linspace(1500., 4000., 26, dtype=torch.float64, device=dev),
                            torch.logspace(4., 8., 41, dtype=torch.float64, device=dev), indexing="ij")
    T0, P0 = T0.reshape(-1), P0.reshape(-1)
    y = torch.zeros(2, T0.numel(), dtype=torch.float64, device=dev)
    y[0] = 0.75  # H2, H; He (species 0) is the rest
    rho = P0 / (R * T0 * ((1. - y.sum(0)) * inv_mu[0] + y[0] * inv_mu[1]))
    V0 = n9.compute("DY->V", [rho, y])
    U = n9.compute("VT->U", [V0, T0])
    # the flag is live on this card: NASA-9 energy differs from constant cv
    assert ((th["false"].compute("VT->U", [V0, T0]) - U).abs() / U.abs()).max().item() > 1e-3

    diag, y1 = torch.zeros_like(rho).unsqueeze(-1), y.clone()
    n9.forward(rho, U, y1, False, diag)
    V = n9.compute("DY->V", [rho, y1])  # rho * y per species
    temp, c = n9.compute("VU->T", [V, U]), V * inv_mu  # c [mol/m^3]
    res = 2 * torch.log(c[:, 2] * R * temp) - torch.log(c[:, 1] * R * temp) - log_kp(temp)
    assert int((diag < 0).sum()) == 0
    assert ((n9.compute("VT->U", [V, temp]) - U).abs() / U.abs()).max().item() <= 1e-12
    assert res.abs().max().item() <= 1e-5
    assert ((y1[0] + y1[1]) - (y[0] + y[1])).abs().max().item() <= 1e-14
    assert (c[:, 2] > 0).all()  # H appears
