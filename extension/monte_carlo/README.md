# Monte Carlo UQ of tsunami wave height

Samples the single-patch Okada source from `../tohoku/priors.py`, propagates each sample with the
shallow-water model `../tohoku/model.py` (same setup as `../tsunami/tsunami.py`), records gauges, and analyses the ensemble.

    python mc_tsunami.py -n 1000 --hours 3 --res 3 --workers 4 --out results   # run, resumable
    python mc_analyze.py                  # statistics, histograms, series, Spearman and Sobol sensitivities
    python mc_convergence.py              # convergence of the estimators with N

| File | Content |
|---|---|
| `mc_tsunami.py` | runs the samples (`--mode future --mw 8.5` for the other prior; `--workers N`; `--out DIR`) |
| `mc_analyze.py` | statistics and plots of the QoIs, sensitivities (`--no-sobol` to skip Sobol, `--all-gauges`) |
| `mc_sobol.py` | Sobol indices (called by `mc_analyze.py`, also runnable alone) |
| `mc_convergence.py` | convergence analysis (`--qoi ...` to select QoIs) |
| `mc_common.py` | loading of a results folder, QoI definitions, plotting helpers |

## Simulation
Gauges (`tohoku.gauges.all_gauges`): those of `tsunami.py`, the rows of `../data/observations/gauges.csv` (observed gauges),
four offshore points (`EXTRA_GAUGES` in `tohoku/gauges.py`, positions are guesses, edit them). Gauges outside the domain are skipped.
Per sample and gauge, `results/sample_XXXXX.npz` holds `eta_max`, `eta_min`, `amp`, `t_arrival` and the series
`eta_ts` (every `--ts-dt` s). `config.json` (including `bc` and the model `domain`) blocks resuming with different settings; folders
written before these two were recorded count as `bc="out"` on the old 138-153 E, 33-43 N domain.

## Quantities of interest (computed in the analysis)
`eta_max`, `eta_min` (peak crest / trough), `amp` (their difference), `t_arrival` (first |eta - eta(0)| > 0.1 m,
60 s resolution), `t_peak` (time of the peak), `rms` (rms elevation, a wave-energy proxy).
Only gauges with an observed or deterministic-run record are analysed (`--all-gauges` for the rest).

## Output layout (`figures/`, gitignored; one file per gauge and quantity)
    analysis/summary/            summary.csv (all QoIs), exceedance.csv (P(eta_max > 0.5/1/2/3 m), --thresholds)
    analysis/timeseries/         <gauge>.png: ensemble band, observed record (red), deterministic run (dashed)
    analysis/histograms/<qoi>/   <gauge>.png (peak crest: observed time window, with the observed peak)
    analysis/sensitivity/spearman/<qoi>.png
    analysis/sensitivity/sobol/  <qoi>/<gauge>.png, <qoi>_heatmap.png, <qoi>.csv
    convergence/<qoi>/           mean/, stderr/, percentiles/, ks/ (<gauge>.png), table.csv

## Sobol indices (`mc_sobol.py`)
No extra simulations: a polynomial surrogate (degree and ridge chosen by leave-one-out error) of each QoI on the
nine independent prior inputs (potency, length, width, strike, dip, rake, top_depth, along, cross) is fitted to the
samples; S1 (first order) and ST (total) are computed on it with Saltelli pick-freeze and Jansen estimators, drawing
inputs from the prior. Plots show S1, ST with 95 % bootstrap intervals and, as a model-free check, S1 from the raw
samples (black dots). Intervals cover the pick-freeze sampling only, NOT the surrogate error: judge that with the
leave-one-out R2 in the plot title and heat-map labels (low R2 means the indices are unreliable). Use >= 200 samples.
Validated against exact indices for an additive and an interaction test function. 'tohoku' prior only.

## Convergence (`mc_convergence.py`)
Running mean with CLT band and random reorderings; standard error vs N against the N^-1/2 rate (analytic and from
random subsets, fitted slope in the title); bootstrap CIs of the 2.5/50/97.5 % percentiles; KS distance to the full
CDF; `table.csv` gives the N needed for 5/2/1 % relative standard error. The reference is the full ensemble, so the
last points understate the error. Time QoIs near zero mean give meaningless relative-error counts.

Limits: no run-up (see `tsunami.py`); results inherit the prior limitations in `../priors/README.md`.
