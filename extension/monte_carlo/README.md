# Monte Carlo UQ of tsunami wave height

Samples the single-patch Okada source from `../tohoku/priors.py`, propagates each sample with the
shallow-water model `../tohoku/model.py` (same setup as `../tsunami/tsunami.py`), records gauges, and analyses the ensemble.

    python mc_tsunami.py -n 1000 --hours 3 --res 3 --order 2 --workers 4        # 1000 more samples, appended
    python mc_tsunami.py --stop-at $(( $(date +%s) + 3600 )) --workers 4         # as many as fit in an hour
    python mc_analyze.py                  # statistics, histograms, series, Spearman and Sobol sensitivities
    python mc_convergence.py              # convergence of the estimators with N

| File | Content |
|---|---|
| `mc_tsunami.py` | runs the samples (`--mode future --mw 8.5` for the other prior; `--workers N`; `--out DIR`) |
| `mc_analyze.py` | statistics and plots of the QoIs, sensitivities (`--no-sobol` to skip Sobol, `--all-gauges`) |
| `mc_sobol.py` | Sobol indices (called by `mc_analyze.py`, also runnable alone) |
| `mc_convergence.py` | convergence analysis (`--qoi ...` to select QoIs) |
| `mc_store.py` | the common results file `mc_samples.bin`: format, safe appends from many jobs, `read()` |
| `mc_common.py` | loading of a results folder, QoI definitions, plotting helpers |

## Simulation
Gauges (`tohoku.gauges.all_gauges`): those of `tsunami.py`, the rows of `../data/observations/gauges.csv` (observed gauges),
four offshore points (`EXTRA_GAUGES` in `tohoku/gauges.py`, positions are guesses, edit them). Gauges outside the domain are skipped.
Each spatial order (`--order 1`: first order, `--order 2`: MUSCL, minmod-limited) and grid resolution (`--res`,
arc-minutes) has its own folder, `MC-RESULTS.ORDER.<order>.RES.<res>/` (`tohoku.paths.mc_results`), and its own
figures, `figures/MC-RESULTS.ORDER.<order>.RES.<res>/`. The analysis scripts pick the folder from `--order` and
`--res` (default 1 and 3); `--results` and `--out` override. Files written before the order was recorded count as
first order.

All samples of all jobs of one folder go into ONE file, `mc_samples.bin` (format in `mc_store.py`). Each sample is one record:
the source parameters, its seed keys, and per gauge `eta_max`, `eta_min`, `amp`, `t_arrival` and the series `eta_ts`
(every `--ts-dt` s). Failed samples are kept with `ok = 0` and the error message, so failures can be counted.
The file header stores the settings (seed, mode, hours, res, cfl, bc, domain, ...). A job with other settings refuses to
add to it: use another `--out`. Read the file with `mc_store.read(path)` or `mc_common.load_results(folder)`.
Folders of older runs (one `sample_XXXXX.npz` per sample, `config.json`) are still read by the analysis.

## Many jobs on one file (`../../run_mc.sh`)
Any number of jobs, on any nodes, at the same time or later, can append to the same file. Writers take a POSIX lock
on the file (works across nodes on NFSv4, released if a process dies), and a record cut off by a crash is dropped
by the next writer. Each sample has its own random stream,
`SeedSequence(seed, spawn_key=(job id, array task id, session, worker, k))`, with a random session number per run
(a job restarted by the batch system keeps its id), so no two jobs or workers draw the same sample, and any sample
can be redrawn from its stored keys (`mc_tsunami.draw`). Because samples are independent draws, the file is a valid
Monte Carlo sample at any moment, also when jobs stop at their time limit.

    qsub -t 1-8 -N mc_o2_r3 -v ORDER=2,RES=3 run_mc.sh     # from the repository root: 8 nodes x 24 workers, 48 h
    qsub -hold_jid mc_o2_r3 -pe smp 1 -l h_rt=2:00:00 -v ANALYZE_ONLY=1,ORDER=2,RES=3 run_mc.sh

Jobs stop starting samples shortly before `--stop-at` (set from the wall-time limit in `run_mc.sh`). The log shows,
per worker, a line per finished sample and, for samples longer than `--progress-every` (600 s), their progress;
every `--summary-every` (900 s) a job summary with the rate and the total number of samples in the file.

## Quantities of interest (computed in the analysis)
`eta_max`, `eta_min` (peak crest / trough), `amp` (their difference), `t_arrival` (first |eta - eta(0)| > 0.1 m,
60 s resolution), `t_peak` (time of the peak), `rms` (rms elevation, a wave-energy proxy).
Only gauges with an observed or deterministic-run record are analysed (`--all-gauges` for the rest).

## Output layout (`figures/MC-RESULTS.ORDER.<order>.RES.<res>/`, gitignored; one file per gauge and quantity)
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
For a polynomial chaos counterpart (fixed design, PCE surrogate, validated against these samples) see `../pce/`.
