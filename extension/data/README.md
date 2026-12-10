# Input data

Every input of the extension; locations are defined once in `tohoku/paths.py`.

| Path | Content | Used by |
|---|---|---|
| `bathymetry/etopo_138.0_155.0_33.0_46.0_1min.npz` | ETOPO 1' elevation of the model domain (NOAA ERDDAP `etopo180`); re-downloaded if missing | `tohoku/bathymetry.py` |
| `bathymetry/etopo_138.0_153.0_33.0_43.0_1min.npz` | Same for the old domain (`constants.LEGACY_DOMAIN`), kept to reproduce earlier runs | `tohoku/bathymetry.py` |
| `bathymetry/etopo_overview_135.0_160.0_29.0_48.0_4min.npz` | Coarse 4' ETOPO of the wider region, for the gauge map | `tsunami/plot_gauges.py` |
| `source_models/usgs_tohoku_complete_inversion.fsp` | USGS/NEIC finite-fault model (Hayes 2011/2014), 325 subfaults | `tohoku/sources.py` |
| `source_models/inversion_models_goda2014.csv` | 11 models: M0, L, W, angles, mean slip | `priors/plot_priors.py` |
| `source_models/point_and_uniform_solutions.csv` | CMT / W-phase solutions and GSI two-fault model | `priors/plot_priors.py` |
| `source_models/moments_wong32.csv` | M0 and Mw for 32 models (see below) | not used by code |
| `observations/gauges.csv` | Gauge registry: name, lon, lat, record file ([details](observations/README.md)) | `tohoku/gauges.py` |
| `observations/dart_*_detided.txt`, `dart_stations.csv` | 4 near-field DART gauges, de-tided, 12 h after the quake | gauge registry |
| `observations/dart_21418_2011.txt.gz` | Raw NDBC DART 21418 record of March 2011 | `tsunami/dart_compare.py` |
| `observations/nowphas_*_detided.txt` | NOWPHAS GPS buoys, de-tided (made by `observations/nowphas_to_gauges.py`) | gauge registry |
| `observations/observed_heights.txt` | 5,097 coastal heights (provenance unconfirmed, see below) | not used by code |

## Provenance

| File | Notes |
|---|---|
| inversion_models_goda2014.csv | 11 models: M0, L, W, angles, mean slip |
| moments_wong32.csv | M0 and Mw for 32 models (their Mw uses a 9.1 constant, not 9.05). Transcribed by web fetch; the 6 moments I compared with Goda's table agree. Not used by the sampler |
| point_and_uniform_solutions.csv | CMT / W-phase solutions and GSI two-fault model |
| dart_*_detided.txt, dart_stations.csv | 4 near-field deep-ocean gauges, 12 h after the quake |
| observed_heights.txt | 5,097 coastal heights. The repository calls them observations but names no survey; confirm provenance (Joint Survey Group reports 5,247 points) |

The DART and height files come from https://github.com/rjleveque/tohoku2011-paper1
(commit 7134f56; MacInnes et al. 2013). I saw no licence file; check before redistributing.

## Download separately

- Published seafloor-deformation grids (8 sources) and ETOPO 1' / 4' bathymetry:
  `git clone https://github.com/rjleveque/tohoku2011-paper1`
- Raw NOAA DART records:
  https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu/data_20110301to20110320.zip
- GEBCO_2026 bathymetry (15"): https://www.gebco.net/data-products/gridded-bathymetry-data
- J-EGG500 bathymetry around Japan (500 m): https://www.jodc.go.jp/data_set/jodc/jegg_intro.html
- Inundation studies need finer coastal elevation data than any of these; not located here.

