# Part 3 TS1 post-processing

For the second-order TS2 simulations, mesh refinement, plots, and tables, run
`python tests/Part_3/TS2/run_all.py --kind study -j 2 --resume`.
The meshes and snapshot times match Part 2 exactly; all study solvers use `p=2`.
See the [TS2 runner instructions](../../tests/Part_3/TS2/README.md) and
[refinement methodology](../../tests/Part_3/TS2/refinement/README.md).

To plot saved TS2 data without simulations, run
`python post_processing_utilities/part3/plot_ts2.py --require-complete`.
This selects Part 2's mesh levels and requires all requested field snapshots.
Extra cached finer meshes are preserved and excluded. Plots are written under
`tests/Part_3/TS2/refinement/figures/refinement/`.

Processes existing `tests/Part_3/TS1` results for T1, T2, T3, T4, T8,
T10, T14, and T16. Simulation scripts and results are left unchanged.
The structure follows `../part2`: `cases.py`, `run.py`, and `make_report.py`.

From the repository root:

```bash
python post_processing_utilities/part3/run.py
python post_processing_utilities/part3/make_report.py
```

Pass case names to either script to select cases, for example `T1 T14`.
`run.py --resume` skips cached results. Rerun without `--resume` after updating
simulation results. The scripts resolve paths relative to their own location
and can run from any working directory.

`run.py` writes compact NPZ files in `data/`. It selects the saved snapshots
nearest 0, T/4, T/2, 3T/4, and T and removes duplicate selections. It does not
interpolate in time; all plot labels show actual saved times.
Missing cases are reported and skipped in a full-suite run. Explicitly
requesting a missing case returns a nonzero exit status.

`make_report.py` writes 1D profile plots or 2D density/scalar contour panels in
`figures/`, with shared contour limits within each case. CSV and LaTeX tables
in `tables/` give cell count, final time, and final field extrema.
T10 plots the saved free-surface elevation `eta`; T14 and T16 plot density;
the scalar transport and Burgers cases plot `q`.

These summaries describe existing runs. They do not infer convergence orders
from a single mesh or label a numerical reference as an exact solution.

## Second-order accuracy studies

The existing `../convergence.py` utility runs a new simulation at each mesh
resolution and writes error/order tables and plots. To apply it to all four
smooth Part 3 TS1 cases, using the reconstruction in each simulation script:

```bash
MPLBACKEND=Agg python post_processing_utilities/part3/accuracy.py
```

To compare minmod, Superbee, and unlimited MUSCL reconstruction:

```bash
MPLBACKEND=Agg python post_processing_utilities/part3/accuracy.py --slope-method all
```

Select cases with positional names (`T1 T3 T4 T16`). Other options:
`--slope-method minmod`, `--slope-method superbee`,
`--slope-method unlim_MUSCL`, `--no-plots`, and
`--levels 20 40 80 160` (overrides levels for every selected case; at least four
strictly increasing levels are required). Each invocation reruns the selected
studies and replaces their corresponding reports. `--slope-method both`
retains the minmod/unlimited comparison without Superbee. The two 2D cases cost more
than the 1D cases.

Default levels are 25, 50, 100, 200, 400 cells for T1/T3; 20, 40, 80,
160 cells per axis for T4; and 20x14, 40x28, 80x56, 160x112 for T16.
All cases use `p=2`, Rusanov flux, and RK4. The default slope method is minmod
for T1/T3/T4 and unlimited MUSCL for T16, matching their `p3.*.py` scripts. T16 uses
`NavierStokes(mu=0)` to solve Euler. A fixed `dt/min(dx)` is used across
levels (apart from the final shortened step), following project Remark 13.
Errors are measured at the prescribed final time against three-point
Gauss-Legendre exact **cell averages**, using volume-normalized L1/L2 and
maximum Linf norms. Initialization uses cell-center samples, matching the
simulation drivers (a second-order initialization).

Outputs are saved separately from the original simulations:

- `tests/Part_3/TS1/P3.*/convergence/T*_minmod_convergence.{txt,tex,pdf}`
  and the equivalent `superbee` and `unlim_MUSCL` files.
- `T*_{minmod,superbee,unlim_MUSCL}_solutions.pdf` beside those tables: every mesh
  and exact solution for 1D; finest numerical/exact/error panels for 2D.
- `post_processing_utilities/part3/tables/accuracy_<slope-method>_summary.csv`:
  finest-pair orders and all-level fitted orders for every conserved variable.
  This summary contains only the cases selected in that invocation.

T3 uses the conservative characteristic solution of
`q_t + (beta(x) q)_x = 0`, including the `beta(X0)/beta(x)` factor. A simple
shift by the local velocity is not an exact solution for this problem.

Interpret the measured orders rather than treating `p=2` as a pass: minmod
clips smooth extrema and can reduce L2/Linf convergence, while coarse meshes
can obscure the asymptotic rate. Also, T4's Gaussian is continuous but has a
first-derivative mismatch at the periodic boundary; its Linf rate need not
reach two. The vortex's nearest-image periodic extension has a very small
seam mismatch. The available slope methods are minmod, Superbee, and unlimited MUSCL
(`unlim_MUSCL`, formerly named `centered`).

### Results on the default levels

The generated `accuracy_all_summary.csv` reports these finest-pair L1 orders:

| Case / variable | Minmod | Superbee | Unlimited MUSCL |
| --- | ---: | ---: | ---: |
| T1 / q | 1.894 | 1.913 | 1.998 |
| T3 / q | 1.883 | 1.556 | 2.004 |
| T4 / q | 1.622 | 1.690 | 1.793 |
| T16 / density | 0.721 | 0.725 | 1.945 |

These results do **not** verify second-order accuracy for every method/case.
The default simulation choices correspond to the minmod column for T1/T3/T4
and the unlimited MUSCL column for T16. The CSV and per-case tables include all
three norms and all four conserved variables for T16. In particular,
T16's unlimited MUSCL momentum/energy finest-pair orders exceed two while their
all-level fits are about 1.90--2.04: one pair alone does not establish an
asymptotic rate. The much smaller density perturbation and coarse meshes
also warrant care when interpreting the T16 density rates.

Superbee does not uniformly improve convergence on these levels. For T16
density its finest-pair Linf order is negative (about -0.364); the maximum
error increases from n=80 to n=160, even as L1 decreases. Consult all three
norms when assessing the limiter comparison.

## Non-smooth TS1 accuracy studies

Run the same three-method comparison for T2, T8, T10, and T14:

```bash
MPLBACKEND=Agg python post_processing_utilities/part3/accuracy.py --suite nonsmooth --slope-method all
```

`--suite smooth` remains the default. `--suite all` selects all eight TS1
cases. Explicit positional case names override the suite selection, for example
`accuracy.py T8 T14 --slope-method all`.

Every non-smooth case uses 100, 200, 400, 800, and 1600 cells, `p=2`, RK4,
and Rusanov flux (matching the Part 3 simulation scripts). The slope options
are minmod, Superbee, and unlimited MUSCL. The timestep ratio is fixed across
meshes: `dt/dx = 0.4` for T2/T8 and `0.4/MAX_SPEED` for T10/T14, where
`MAX_SPEED` is computed from the exact Riemann solution.

| Case | Problem | Error measurement time |
| --- | --- | ---: |
| T2 | Periodic composite-wave advection | 2 |
| T8 | Inviscid Burgers rarefaction and shock | 0.4 (`t_star/2`, Remark 11) |
| T10 | Shallow-water dam break | 2 |
| T14 | Euler Sod shock tube | 0.2 |

Reports have the same layout as the smooth studies:
`tests/Part_3/TS1/P3.*/convergence/T*_<method>_convergence.{txt,tex,pdf}`
and `T*_<method>_solutions.pdf`. Each solution plot overlays the exact
cell averages and all five numerical meshes for each conserved variable.
The combined CSV is
`post_processing_utilities/part3/tables/accuracy_nonsmooth_all_summary.csv`;
the smooth summary is preserved. Mixed smooth/non-smooth selections use
`accuracy_combined_<slope-method>_summary.csv`.

Reference cell averages use three-point Gauss quadrature, split at known
wave locations (shocks, contacts, rarefaction edges, and T2 profile pieces).
The optional `exact.breakpoints(t)` attribute enables this in
`../convergence.py`; the smooth studies retain their original quadrature.
This avoids integrating across a jump with a whole-cell Gauss rule.
As before, initial conditions are sampled at cell centers.

Discontinuous solutions do not generally retain the method's formal smooth
second-order accuracy. Report L1, L2, and Linf rates separately: shock and
contact errors can dominate, and Linf errors need not decrease. Unlimited
MUSCL can oscillate at jumps. These studies measure the achieved rates
without imposing an expected order of two.

### Non-smooth results on the default levels

Finest-pair L1 orders (800 to 1600 cells):

| Case / variable | Minmod | Superbee | Unlimited MUSCL |
| --- | ---: | ---: | ---: |
| T2 / q | 0.949 | 0.790 | 0.827 |
| T8 / q | 1.000 | 1.000 | 0.988 |
| T10 / density | 0.911 | 0.751 | 0.836 |
| T14 / density | 0.775 | 0.639 | Failed |

Unlimited MUSCL for T14 produces non-finite states at all five refinement
levels under the same timestep policy. Its error norms and orders are
unavailable (`nan`), its CSV rows have `status=failed`, and its plots/tables
identify the failed levels. The other eleven comparisons have `status=ok`,
meaning finite measured errors; this does not imply a particular convergence
order or monotone error reduction. For example, T10 with Superbee has negative
finest-pair L2 orders for both conserved variables, and several Linf orders
are negative. Use the complete per-variable tables and CSV alongside the L1
summary above. The CSV now includes a final `status` column for future runs
of either suite.

## Per-test L2 convergence figures

Regenerate the log-log comparisons directly from existing convergence tables
(no simulations are rerun):

```bash
python post_processing_utilities/part3/plot_accuracy.py
```

By default this writes all eight TS1 figures. Select cases with positional
names (`T1 T14`) or use `--suite smooth` / `--suite nonsmooth`.
Each test has one figure showing volume-normalized L2 error versus mesh
spacing for unlimited MUSCL, minmod, and Superbee. T10, T14, and T16 show density only; the scalar tests show q. A dashed line shows ideal second-order
convergence, proportional to `h^2`. Its arbitrary vertical position is anchored
at half the coarsest error of the first available method, separating it from
the measured curves. Failed methods are annotated inside the affected panel and have no
invented error curve.

PDF and 300-dpi PNG files are saved beside the original tables:
`tests/Part_3/TS1/P3.*/convergence/T*_l2_comparison.{pdf,png}`.
The plotted values come from the saved TXT tables (four-decimal scientific
notation); existing errors, orders, and simulations are unchanged.
Future `accuracy.py --slope-method all` runs also refresh each selected test's
L2 comparison automatically unless `--no-plots` is passed. The earlier
per-method plots remain available.

To combine all eight tests into a four-column, two-row figure:

```bash
python post_processing_utilities/part3/plot_accuracy.py --overview
```

This writes `tests/Part_3/TS1/TS1_l2_convergence.pdf` (vector) and
`TS1_l2_convergence.png` (600 dpi). Tests are ordered T1, T2, T3, T4 across
the first row and T8, T10, T14, T16 across the second. Each labeled subfigure
shows density for T10/T14/T16 and q for scalar tests, with the method curves
and ideal second-order reference lines from the individual plots.

The overview uses square plotting panels and one shared legend below the
4-by-2 grid. The vertical label is `$L_2$ error`; the dashed reference is
labeled `Ideal 2nd order`. Individual figures use the same square panels
and simplified labels, with a figure-level legend.

The overview is sized for `\includegraphics[width=0.9\linewidth]{...}` in
`docs/final_report/final_report.tex`: a 6.5-inch text width gives a 5.85-inch
figure. The overview follows a compact publication style: 9.5-point test
titles, 8.5-point axis labels, 7-point tick labels, 1.1-point method curves,
and a 0.85-point reference line. Strict 12-point sizing is no longer enforced.
Square panels have decimal mesh-spacing ticks, light major grids, individual
`$L_2$ error` vertical labels, short `h` horizontal labels, and a single-row
shared legend. The PDF is vector graphics; the PNG is 600 dpi. If the LaTeX linewidth changes, pass
its width in inches, for example:

```bash
python post_processing_utilities/part3/plot_accuracy.py --overview --linewidth-inches 6.5
```
