# Polynomial chaos expansion (PCE) of tsunami wave height

The PCE counterpart of `../monte_carlo/`. Same model (`../tohoku/model.py`), same prior
(`../tohoku/priors.py`, 'tohoku' mode), same gauges and quantities of interest (QoIs). Instead of
many random runs, the model is run at the points of a fixed experimental design. A polynomial
surrogate is fitted to those runs, and the mean, variance, percentiles and Sobol indices come from
the surrogate. The method follows `PCE_Sensitivity_Analy/PCE.ipynb`: Latin hypercube design,
total-degree basis, least-squares fit, statistics from the coefficients, and a convergence study.

    python pce_tsunami.py -n 5000 --order 2 --res 3 --workers 8   # -> PCE-RESULTS.ORDER.2.RES.3/pce_samples.bin
    python pce_analyze.py --order 2 --res 3       # validated against MC-RESULTS.ORDER.2.RES.3
                                                  # -> figures/PCE-RESULTS.ORDER.2.RES.3/
    qsub -t 1-4 -N pce_o2_r3 -v ORDER=2,RES=3 run_pce.sh   # on the cluster, from the repository root

Each spatial order and grid resolution has its own folder and figures, named as above; the analysis
compares with the Monte Carlo run of the same order and resolution (`--results`, `--mc`, `--out` override).

| File | Content |
|---|---|
| `pce_inputs.py` | the nine independent inputs, the design (`lhs`, `sobol`, `random`), mapping inputs -> fault source |
| `pce_basis.py` | the PCE: orthonormal mixed Legendre/Hermite basis, fit, LOO error, moments, Sobol indices |
| `pce_tsunami.py` | runs the design, shared between any number of jobs, into one file |
| `pce_analyze.py` | degree selection, statistics, Sobol indices, MC validation, convergence study, figures |

## Inputs
Six inputs are uniform: length, width, strike, dip, rake, top_depth (Legendre polynomials). Three
are normal: log10 potency and the along- and cross-strike shifts (Hermite polynomials). The
distributions are read from `priors.TOHOKU`. Slip, Mw and the centroid position are derived exactly
as in `priors.sample`, which `pce_inputs.source` reproduces to the last bit. The 'future' prior
correlates L and W and is not supported.

## Differences from the notebook's `PCESurrogate`
* Mixed families: each input has its own polynomial family.
* The basis is orthonormal. Hermite polynomials are divided by sqrt(n!). The notebook uses
  `hermitenorm` without this factor, which makes its variance and Sobol formulas wrong for normal
  inputs at degree 2 and above.
* Evaluation is vectorised, and all outputs (every gauge, QoI and time of the series) are fitted
  with one QR.
* The degree is chosen per output by leave-one-out (LOO) error, computed in closed form. Only
  degrees with N >= 2 x (number of terms) are tried, the notebook's rule. For 9 inputs: p = 3 has
  220 terms, p = 4 has 715, p = 5 has 2002 (5000 runs allow p <= 5).

## Validation and convergence
The Monte Carlo runs are an independent random test set from the same prior. The analysis reports
the R2 of the PCE predictions on them and compares PCE with MC for the mean, standard deviation,
percentiles and P(eta_max > threshold). Without MC runs (`--mc ''`), 10 % of the design is held
out, as in the notebook. The convergence study plots test error against training-set size for each
degree, on random subsets of the design.

Arrival and peak times are read off the 60 s gauge series. They are step functions of the inputs,
which polynomials fit poorly: check their LOO error and test R2 before using their Sobol indices.

## Output (`figures/PCE-RESULTS.ORDER.<order>.RES.<res>/`)
    summary.csv, exceedance.csv, sobol_S1.csv, sobol_ST.csv, sobol_S2.csv (5 largest pairs per output)
    sobol/<qoi>_{ST,S1}.png   validation/<qoi>.png   compare/<qoi>.png
    timeseries/<gauge>.png    convergence/<qoi>.png, convergence.csv
