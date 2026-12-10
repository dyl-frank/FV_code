# Observed gauge data

`gauges.csv` lists gauges (name, lon, lat, optional record file, relative to this folder; read by
`tohoku/gauges.py`). `monte_carlo/` records every listed
gauge in the simulation and `mc_analyze.py` overlays the record (red) on the ensemble bands, marks its
peak (after the first 15 min, to skip seismic noise) on the histograms and prints it against the percentiles.

To add a gauge, append a row and put a de-tided two-column file (seconds after the origin time, eta [m])
next to the others. Positions must be the real ones; check them against the source paper.

## Sources in use
- **DART 21418, 21401** (and 21413, 21419, outside the model domain): NOAA/NDBC, de-tided records `dart_*_detided.txt`.
  `dart_21418_2011.txt.gz` is the raw NDBC file read by `tsunami/dart_compare.py`.
- **NOWPHAS GPS wave buoys** 802, 803, 804, 806, 807 (125-240 m deep off Iwate, Miyagi, Fukushima): 1 Hz raw GPS from
  https://nowphas.mlit.go.jp/pastdata/?lng=eng (file `2011TohokuTsunamiDataPack_en.zip`, ~65 MB). Positions come
  from the GPS data itself. Convert with `python nowphas_to_gauges.py PATH/TO/2011TohokuTsunamiDataPack_en.zip`
  (60 s medians, de-tided, time zero = origin time; rewrites the NOWPHAS rows of `gauges.csv`).
  The records stop ~29 min after the earthquake, so they cover the first crest only; 801 has no usable data.
  Heights are relative to the buoy's GPS reference, with a 60 s median that smooths the steepest crest.

## Candidates not yet included
- Cabled seafloor pressure gauges TM1 (~1600 m deep) and TM2 (~1000 m) off Kamaishi (Maeda et al. 2011, EPS 63:803):
  no raw download found, only digitised figures (ERI outreach page).
- NOAA NGDC DART 15 s data (https://ngdc.noaa.gov/hazard/dart/2011honshu_dart.html) for finer sampling.
