"""VU->T on the NASA-9 energy is one per-cell Newton on the 1 K table, with no host read (T388 commit 3).

Under use-nasa9-cp, VU->T ran the torch Newton of ThermoY::solve, which in the default (eager) mode
reads its convergence test back to the host once per iteration. The thermo table now carries the NASA-9
u/R as a 1 K cubic Hermite table of h/R - T (the polynomial outside 200-6000 K), and VU->T runs one
fused per-cell Newton on it: no aten::_local_scalar_dense (host read) during the call, and T is
recovered from VT->U to 1e-10 on 150-7000 K, inside and outside the table and across Tmid = 1000 K.
"""
import pytest
import torch
from kintera import ThermoOptions, ThermoY

CARD = """reference-state: {Tref: 0., Pref: 1.e5, use-nasa9-cp: true}
species:
  - {name: He, phase: gas, composition: {He: 1}, cv_R: 1.5}
  - {name: H2, phase: gas, composition: {H: 2}, cv_R: 2.5}
  - {name: H, phase: gas, composition: {H: 1}, cv_R: 1.5, u0_R: 28324.3}
reactions:
  - {equation: 2 H <=> H2, type: nucleation,
      rate-constant: {formula: antoine, A: 6.5003, B: 24602.2, C: 37.0}}
"""
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def host_reads(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        fn()
    return sum(e.count for e in prof.key_averages() if e.key == "aten::_local_scalar_dense")


@pytest.mark.parametrize("device", DEVICES)
def test_vu_to_t_on_table(tmp_path, device):
    (path := tmp_path / "n9.yaml").write_text(CARD)
    dev = torch.device(device)
    th = ThermoY(ThermoOptions.from_yaml(str(path)))
    th.to(dev)
    T0 = torch.cat([torch.linspace(150., 7000., 2741, dtype=torch.float64),
                    torch.tensor([999.5, 1000., 1000.5, 200., 6000.], dtype=torch.float64)]).to(dev)
    y = torch.stack([torch.full_like(T0, .5), torch.full_like(T0, .3)])  # H2, H; He the rest
    V = th.compute("DY->V", [torch.full_like(T0, .1), y])
    U = th.compute("VT->U", [V, T0])
    th.compute("VU->T", [V, U])  # tables built before the count
    out = {}
    assert host_reads(lambda: out.setdefault("T", th.compute("VU->T", [V, U]))) == 0
    assert ((out["T"] - T0).abs() / T0).max().item() <= 1e-10
