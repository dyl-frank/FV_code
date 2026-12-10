# Tohoku-Oki single-patch tsunami source: Monte Carlo inputs

Compiled 27 November 2026.

## Use

The sampler is `tohoku/priors.py`, the Okada solution `tohoku/okada.py`:

```python
from tohoku import priors as tp
from tohoku.sources import sample_displacement

s = tp.sample(1000, seed=0)             # or tp.sample(1000, mode="future", mw=8.5)
for i in range(1000):
    # offsets are taken from each sample's own centroid
    eta0 = sample_displacement(lon_grid, lat_grid, s, i)
    # run the tsunami solver from eta0 (see tohoku/model.py and monte_carlo/mc_tsunami.py)
```

`python -m tohoku.priors` (from `extension/`) prints sample percentiles.
`python check_priors.py [path/to/tohoku2011-paper1/sources]` repeats the checks below.
`python plot_priors.py` writes diagnostic plots (PNG) to `priors/figures/`.
`python makefigs.py [OUTDIR]` rebuilds the compact `priors.pdf` and `uplift.pdf` (default `priors/figures/`).
Published values used by the plots are in `../data/source_models/`.

## Priors, 'tohoku' mode

DATA = fitted to or bounded by published values. CHOICE = my judgement; vary it.

| Variable | Distribution | Basis |
|---|---|---|
| potency L*W*slip | log10 ~ N(12.000, 0.074) m^3 | DATA: 11 inversions, Goda et al. 2014 |
| length | U(340, 500) km | CHOICE: published grids 340-625 km; Thingbaijam effective ~350; GSI ~380 |
| width | U(100, 220) km | CHOICE: GSI uniform-slip 90-130; inversion grids 200-260 |
| slip | potency / (L W) | follows from the above |
| strike | U(192, 203) deg | DATA range, uniform shape assumed |
| dip | U(9, 14) deg | CHOICE: published single values 10-14; variable-dip models span 5-20 |
| rake | U(81, 92.5) deg | DATA range, uniform shape assumed |
| up-dip edge depth | U(0, 10) km | CHOICE |
| up-dip edge position | N(0, 15 km) across, N(0, 30 km) along strike | CHOICE, centred on your baseline's edge |
| centroid depth, lon, lat | derived from edge, width, dip | keeps the fault below the seabed |

## 'future' mode (you supply Mw, 6.68-9.19)

- L, W: lognormal, Thingbaijam et al. 2017 interface relations, truncated at 2 sigma and at data limits.
- L-W residual correlation 0.139: borrowed from Goda et al. 2016 (Table 4).
- slip = M0 / (mu L W), mu = 33 GPa.
- Smaller ruptures move within a 500 x 220 km zone (CHOICE).
- Strike, dip, rake, edge depth as above.
- No magnitude-frequency model is included. You need one for hazard curves.

## Checks (500 samples, seed 1, 0.05 deg grid, 135-150 E, 30-45 N)

`okada_uz` reproduces Okada (1985) Table 2 case 2: strike-slip and dip-slip uz.

| Seafloor quantity | Ensemble 2.5 / 50 / 97.5 % | Your baseline | 8 published models |
|---|---|---|---|
| max uplift (m) | 3.8 / 6.7 / 12.7 | 8.6 | 7.1 to 20.0 |
| max subsidence (m) | -6.2 / -3.2 / -1.8 | -4.0 | -6.5 to -2.0 |
| uplift volume (km^3) | 122 / 177 / 260 | 258 | 123 to 207 |
| subsidence volume (km^3) | -189 / -126 / -86 | -181 | -151 to -74 |

## Limitations

1. **Peak uplift is too low.** The ensemble median is below every published model's maximum.
   Uniform slip cannot concentrate slip near the trench. Treat near-field coastal results as
   conditional on this, or add a second near-trench patch or random slip fields.
2. Priors come from one event's inversions. Their spread is epistemic disagreement, not
   event-to-event variability. The 11 models are not independent (3 Shao, 2 Iinuma versions).
3. Variables are sampled independently except through potency/geometry. No data-based joint
   distribution of orientation and position was found.
4. Implied rigidity M0/potency ranges 31-60 GPa across the 11 models, so slip is sampled from
   potency rather than from Mw. The reported `Mw` in 'tohoku' mode assumes 40 GPa.
5. Instantaneous, static source. No rupture kinematics or landslide contribution.

Input data files and download links: [../data/README.md](../data/README.md).

## Sources

- Goda, Mai, Yasuda, Mori (2014): https://research-information.bris.ac.uk/ws/files/34171843/Goda_Mai_Yasuda_Mori_EPS_2014.pdf
- Goda et al. (2016): https://research-information.bris.ac.uk/ws/files/85936098/Goda_CEJ_2016.pdf
- Thingbaijam, Mai, Goda (2017), BSSA 107:2225 (your PDF)
- Wong, Fan, Gabriel, 32-model comparison: https://par.nsf.gov/servlets/purl/10536422
- Nettles et al. (2011): https://www.ldeo.columbia.edu/~gcmt/projects/CMT/catalog/TOHOKU/Nettles_etal2011.pdf
- W-phase: https://wphase.unistra.fr/events/tohoku_oki_2011/index.html
- Hayes (2011): https://earth-planets-space.springeropen.com/articles/10.5047/eps.2011.05.012
- Ammon et al. (2011): https://link.springer.com/article/10.5047/eps.2011.05.015
- GSI fault model: https://www.gsi.go.jp/cais/topic110422-index-e.html
