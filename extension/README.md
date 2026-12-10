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
    python monte_carlo/mc_tsunami.py -n 1000 --workers 4                              # -> monte_carlo/results/
    python monte_carlo/mc_analyze.py ; python monte_carlo/mc_convergence.py           # -> monte_carlo/figures/
    python data/observations/nowphas_to_gauges.py PATH/TO/2011TohokuTsunamiDataPack_en.zip

Open boundaries use the Flather radiation condition (`bc="flather"`, in `src/CLAW.py` and `src/fast_solver.py`):
outgoing waves leave and the incoming characteristic is held at the sea at rest. Plain extrapolation (`--bc out`)
leaves that characteristic undamped and blew up where the old north edge (43 N) crossed the Hokkaido shelf.

On the cluster: `qsub run_mc.uge`, then `qsub -hold_jid mc_tsunami run_analysis.uge` (from the repository root).
Outputs (`tsunami/output_tsunami/`, `tsunami/figures/`, `monte_carlo/results/`, `monte_carlo/figures/`) are gitignored.
