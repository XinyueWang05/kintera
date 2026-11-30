# H2 <=> 2H benchmark harness (part 1 / part 2 of the kintera speed task)

Benchmark scripts only; nothing under `src/` uses them. They compare the generic route (explicit He/H2/H
species, one gas reaction from YAML) with the fused fork code (lumped H/He species, use-h2-dissociation),
on the same 20000 cells and rows.

## Files
- `driver.py`: states, rows, timing. `Generic` holds the generic route, including the (T, rho) equilibrium
  (`Generic.equil_TV`: secant on ln P over ThermoX, He conserved) and the plan-A PV->T driver (`Generic.PV`: secant on
  T over ThermoX; it stops at max|r| < 1e-6, the TP solver's noise floor, and warm-starts from x0, T0). `Fork` holds the
  fused card.
- `h2h_he.yaml`: the generic deck, identical to `examples/h2_dissociation_nasa9.yaml`. He, H2 and H are ordinary NASA-9
  species (use-nasa9-cp). The reaction is `H2 <=> 2 H` with an **antoine** Kp (A, B, C fitted to the NASA-9 Gibbs energies on
  1500-6000 K by `fit_kp.py`; max |d ln Kp| 9.6e-3 there).
- `lumped.yaml`, `lumped_fused.yaml`: the fork's lumped card, torch path and fused-h2diss (needs the fork's thermo code).
- `compare.py`: generic vs fork against a numpy NASA-9 oracle (`n9ref.py`, which reads `data/nasa9.dat`). `npzdiff.py`:
  per-output bitwise / max-diff between two driver outputs.

## Build and run
Build and install kintera from this checkout as its README says (CPU, or `-DCUDA=ON`), so that `import kintera`
resolves to that build. Then, from the repository root:
```
# CPU, one core: driver.py calls torch.set_num_threads(1) under --time on CPU
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 taskset -c 5 python bench/h2diss/driver.py generic cpu out_cpu.npz --time
# CUDA
CUDA_VISIBLE_DEVICES=0 python bench/h2diss/driver.py generic cuda out_cuda.npz --time
# fork reference (on a build of the fused fork branch): driver.py forkfused {cpu|cuda} ...
python bench/h2diss/npzdiff.py A.npz B.npz          # bitwise / max diff per output
python bench/h2diss/compare.py GENERIC.npz FORK.npz  # accuracy and failed cells
```
`--time` writes `OUT_time.json` with each row's median of 10 calls after 2 warm-up calls (`--reps`), in seconds,
with `torch.cuda.synchronize()` around each call on CUDA. Env: `KFTOL` sets the solver ftol (default: the deck's),
and `KCARD` picks another generic card in this directory.

## States
18000 hot cells (T 1500-6000 K, 120 linear x c 1e-2-1e4 mol/m^3, 150 log) and 2000 cold cells (T 200-1000 K, 40 x c,
50 log). Here c is the lumped molar density with 1.6667 mol H and 0.16667 mol He per lumped mole, and rho = c * mu_lumped.
Units: P [Pa], U [J/m^3], cv and S [J/(m^3 K)], T [K].

## Rows (keys of `OUT_time.json`; generic unless marked)
| key | what one call does |
|---|---|
| P, U, cv, S | ThermoY VT->P, VT->U, VT->cv (frozen composition), PVT->S at the equilibrium composition at (T, rho) |
| TV_equilibrium | that composition: `equil_TV` (ThermoX secant on ln P, up to 40 calls, stops at 1e-14) |
| VU_cold / VU_warm / VU_near | ThermoY.forward (UV equilibrium) + VU->T, started from all H as H2 / the exact equilibrium y / y at 1.02 T |
| VU_frozen | VU->T at the known composition |
| PV_eq_A_cold / PV_eq_A_warm | plan-A PV->T in equilibrium, cold (all H2, ideal-gas T) / warm (x and T at 1.02 T); `calls_A_*` = ThermoX calls |
| PV_eq_ref_1e-14 | the same secant with the old 1e-14 stop (runs all 60 iterations) |
| PV_frozen | ThermoY PV->T at the known composition |
| fork: P, U, cv, S, VU_cold/warm, PV_cold/warm | compute() on the lumped card; cold resets the fused warm-start seeds |

Without `--time` the driver saves every output (P, U, cv, S, cv_eq, x, T from each VU/PV variant, failure flags) for
`npzdiff.py` and `compare.py`. A failed cell is a non-finite value or a T from VU/PV more than 1e-6 off the input T.
