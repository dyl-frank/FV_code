# Airfoil UQ (T20 extension)

This folder takes the spec's T20 problem (Euler flow over a symmetric NACA 0012 half-domain) to steady state. It then propagates uncertainty in the free stream, the equation of state and the geometry with Monte Carlo and non-intrusive PCE. In the proposal this is the high-dimensional case with a non-smooth response, because of the shock.

## Files

| File | Purpose |
|---|---|
| `airfoil_model.py` | The deterministic model. Includes the mesh loader, thickness morph, far-field Euler class, steady solver and surface QoIs. `run_case(mach, gamma, thickness, nref)` is the single entry point. |
| `airfoil_inputs.py` | Uncertain inputs and sampling (MC streams, LHS/Sobol designs). |
| `airfoil_runs.py` | Parallel evaluation, plus npz storage that can be appended to and is tied to the solver settings. |
| `airfoil_base.py` | The basic T20 outline: deterministic runs at M = 0.5 and 0.85, with density field and surface-pressure plots. |
| `airfoil_mc.py` | Monte Carlo driver and analysis. |
| `airfoil_pce.py` | PCE driver and analysis. Reuses `../pce/pce_basis.py`. |
| `airfoil_report_figs.py` | Report figures from the stored MC/PCE results (no new solves): inputs vs outputs with PCE main effects, surface Cp coloured by Mach, and a 2 x 2 PCE validation. Writes to the report's `figures/extension_airfoil/`. |
| `run_uq.py` | Local end-to-end run: a pilot solve at the hardest input corner, then MC, then PCE, each topped up to `-n` runs (default 100, nref 3). |

## Usage

```bash
python run_uq.py                                                     # everything: pilot + 100 MC + 100 PCE on nref 3
python airfoil_model.py --mach 0.85 --gamma 1.4 --thickness 0.12 --nref 0   # one case
python airfoil_base.py --nref 0                                              # T20 baseline -> BASE.NREF.0/
python airfoil_mc.py  -n 100 --workers 8                                     # adds 100 MC samples
python airfoil_pce.py -n 70  --workers 8                                     # 70-point LHS design (2 x terms for p=4, d=3)
python airfoil_mc.py  --analyze-only                                         # re-plot without solving
python airfoil_pce.py --analyze-only
```

Common options: `--nref` (mesh level, default 0), `--tol` (residual drop, 1e-6), `--max-iter`, `--cfl`, `--workers`.

- Results are appended. Running `-n 50` again adds 50 new samples, and MC sample i always uses the same random stream.
- A results file records its solver settings. Adding runs with different settings (nref, tol, etc.) is refused, so runs are never mixed.
- If MC results exist at the same `nref`, the PCE analysis validates against them: R², mean/std comparison, and the error as a function of the number of runs.

## Uncertain inputs

| Input | Distribution | Germ |
|---|---|---|
| Free-stream Mach `mach` | U(0.82, 0.88) | Legendre |
| Ratio of specific heats `gamma` | U(1.37, 1.43) | Legendre |
| Thickness ratio `thickness` | N(0.12, 0.003) | Hermite |

Geometry uncertainty is limited to thickness. The mesh is a symmetric half-domain (symmetry line at y = 0), so angle of attack and camber cannot be represented.

## Quantities of interest

- `cd`: pressure drag coefficient, 2 Fx / (q∞ c)
- `cp_min`: minimum surface Cp
- `x_shock`: shock location, taken as the steepest dCp/dx downstream of the Cp minimum
- `mach_max`: maximum Mach number in the field
- The surface Cp(x) distribution, plotted as a mean ± band

## Changes from the T20 test driver

1. **Characteristic far field.** `tests/P3.20/p3.20.py` uses `subin` on the whole far-field circle. That is fine for the short transient the test runs. When marched to steady state, though, the pressure drifts: Cp > 0 everywhere and the residual stalls near 1e-4. `FarFieldEuler` adds a `farfield` BC, which is an HLL flux between the interior state and the free-stream state. The waves then choose inflow or outflow by themselves.
2. **Steady state by local time stepping.** Each step is RK4 with a per-cell dt = CFL · h / (d · S_max) (spec Part 1, item 5). The run stops when the density residual has dropped by `tol`. At nref0 this takes about 3–5k iterations, roughly 30–40 s per run.
3. **Thickness morph.** Nodes above the surface are shifted by `(t/0.12 − 1) · y_s(x) · w`, with w decaying quadratically over 0.5 chords. The closed-trailing-edge NACA formula matches the cfdedu mesh, so the symmetry line does not move (about 1e-10). Inverted cells raise an error.

## Mesh levels

| nref | cells | M = 0.5 time |
|---|---|---|
| 0 | 647 | ~27 s |
| 1 | 1380 | ~70 s |
| 2 | 2555 | ~180 s |
| 3 | 3907 | ~310 s |
| 4–5 | 8953 / 15682 | longer |

## Verification against spec Figure 15 (nref0)

| Case | Quantity | This code | Spec |
|---|---|---|---|
| M = 0.5 | cp_min | −0.476 | ≈ −0.46 |
| M = 0.85 | cp_min | −0.85 | ≈ −0.99 |
| M = 0.85 | shock x | 0.685 | ≈ 0.75 |
| M = 0.85 | max Mach | 1.27 | — |

At M = 0.85 the shock is smeared and sits too far upstream on the coarse mesh.

## Caveats

- **Numerical drag.** Subsonic flow should have zero drag, but at M = 0.5 the code gives cd = 0.095 (nref0), 0.078 (nref1), 0.062 (nref2) and 0.047 (nref3). This decreases at about order 0.6 and comes from first-order dissipation (leading-edge entropy). On nref0, most of the transonic cd ≈ 0.115 is numerical. Trends and sensitivities in cd are still meaningful, but absolute values are not. Use a finer `nref` for the final runs.
- **Non-smooth QoIs.** `x_shock` and the surface Cp near the shock jump between mesh faces, and the shock moves with M. A global polynomial fits them poorly. In a smoke test, the PCE R² on MC was about 1.0 for cd but 0.74 for x_shock and 0.58 for cp_min. This is the expected contrast with MC and is worth reporting rather than hiding.
- Runs that fail or do not converge are stored with `ok=False` / `converged=False` and left out of the analysis.

Outputs (`BASE.NREF.*`, `MC-RESULTS.NREF.*`, `PCE-RESULTS.NREF.*`) are gitignored.
