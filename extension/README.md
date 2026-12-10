# Extension: 2011 Tohoku-Oki tsunami

All shared code lives in the `tohoku/` package; the other folders hold thin scripts (one per task),
their outputs, and the input data. Every script can be run from any directory.

| Folder | Content |
|---|---|
| `tohoku/` | Library: grid, solver, sources, priors, gauges, paths ([below](#tohoku-library)) |
| `data/` | All inputs: bathymetry, source models, observed gauge records ([details](data/README.md)) |
| `tsunami/` | Deterministic run on real bathymetry, DART comparison, ParaView scene |
| `priors/` | Checks and figures of the Monte Carlo source priors ([details](priors/README.md)) |
| `monte_carlo/` | Monte Carlo propagation of the priors to gauge wave heights, analysis, convergence ([details](monte_carlo/README.md)) |
| `pce/` | Polynomial chaos expansion: design runs, PCE surrogate, statistics, Sobol indices, validation against MC ([details](pce/README.md)) |

## `tohoku/` library

| Module | Content |
|---|---|
| `paths.py` | Every data and output location (change folders here only) |
| `constants.py` | Model domain (138-155 E, 33-46 N), `GRAV`, `H_MIN`, origin time, tide periods, baseline fault |
| `geo.py` | lon/lat to local metres (grid projection; fault-centred offsets) |
| `okada.py` | Okada (1985) vertical seabed displacement |
| `priors.py` | Monte Carlo priors of the single-patch source (`python -m tohoku.priors` prints percentiles) |
| `sources.py` | Initial displacement: USGS finite-fault model, single patch, prior sample |
| `bathymetry.py` | ETOPO grid, cached in `data/bathymetry/` |
| `model.py` | `Domain` (grid + bathymetry), well-balanced solver, Flather open boundaries, gauge recording, `TsunamiModel` |
| `gauges.py` | Gauge sets, `gauge_table()` (kind, record, in domain), registry, observed records, de-tiding, NDBC DART reader |
| `vtk_export.py` | ParaView export, including gauge markers (`python -m tohoku.vtk_export [DIR]`) |

```python
import sys; sys.path.insert(0, "path/to/extension")
from tohoku import priors, sources
from tohoku.gauges import all_gauges
from tohoku.model import Domain, TsunamiModel

dom = Domain(res=3)                                        # built once
model = TsunamiModel(dom, all_gauges(), snapshots=False)   # built once
s = priors.sample(10, seed=0)
for i in range(10):
    eta0 = sources.sample_displacement(dom.LON, dom.LAT, s, i) * dom.ocean
    t, eta = model.run(eta0, hours=2.0)                    # eta: (n_gauges, n_steps)
```

## Scripts

    python tsunami/tsunami.py [--hours 3] [--res 3] [--source usgs|simple] [--bc flather|out] [--plot]   # -> tsunami/output_tsunami/
    python tsunami/dart_compare.py                                                    # -> tsunami/figures/
    python tsunami/plot_gauges.py                                                     # gauge map -> tsunami/figures/gauge_map.png
    pvpython tsunami/tsunami_scene.py [--render | --still] [--dir RUN] [--labels main|all|none] [--no-gauges]
    python priors/check_priors.py | priors/plot_priors.py | priors/makefigs.py        # -> priors/figures/
    python monte_carlo/mc_tsunami.py -n 1000 --order 2 --res 3 --workers 4            # -> monte_carlo/MC-RESULTS.ORDER.2.RES.3/
    python monte_carlo/mc_analyze.py --order 2 --res 3 ; python monte_carlo/mc_convergence.py --order 2 --res 3
                                                                                      # -> monte_carlo/figures/MC-RESULTS.ORDER.2.RES.3/
    python pce/pce_tsunami.py -n 5000 --order 2 --res 3 --workers 4                   # -> pce/PCE-RESULTS.ORDER.2.RES.3/
    python pce/pce_analyze.py --order 2 --res 3                                       # -> pce/figures/PCE-RESULTS.ORDER.2.RES.3/
    python data/observations/nowphas_to_gauges.py PATH/TO/2011TohokuTsunamiDataPack_en.zip

Open boundaries use the Flather radiation condition (`bc="flather"`, in `src/CLAW.py` and `src/fast_solver.py`):
outgoing waves leave and the incoming characteristic is held at the sea at rest. Plain extrapolation (`--bc out`)
leaves that characteristic undamped and blew up where the old north edge (43 N) crossed the Hokkaido shelf.

Spatial order: every model run takes `order=1` (first order) or `order=2` (MUSCL: minmod-limited linear
reconstruction of the deviation from the lake at rest, numba path in `src/fast_solver.py`; the rest state
stays exact). Order 2 costs about 1.6x per time step and gives markedly higher, less diffused wave peaks.
Monte Carlo and PCE runs keep one folder per order and resolution, `MC-RESULTS.ORDER.<order>.RES.<res>`
and `PCE-RESULTS.ORDER.<order>.RES.<res>` (`tohoku/paths.py`), with figures under the same name.

On the cluster, from the repository root (see the header of each script for the options):

    qsub -t 1-8 -N mc_o2_r3 -v ORDER=2,RES=3 run_mc.sh                                       # Monte Carlo, 48 h per node
    qsub -hold_jid mc_o2_r3 -pe smp 1 -l h_rt=2:00:00 -v ANALYZE_ONLY=1,ORDER=2,RES=3 run_mc.sh   # its analysis
    qsub -t 1-4 -N pce_o2_r3 -v ORDER=2,RES=3 run_pce.sh                                     # PCE design runs
    qsub -hold_jid pce_o2_r3 -pe smp 1 -l h_rt=4:00:00 -v ANALYZE_ONLY=1,ORDER=2,RES=3 run_pce.sh # PCE fit and analysis

Outputs (`tsunami/output_tsunami/`, `monte_carlo/MC-RESULTS.*/`, `monte_carlo/figures/`, `pce/PCE-RESULTS.*/`,
`pce/figures/`) and the cluster job logs are gitignored.
