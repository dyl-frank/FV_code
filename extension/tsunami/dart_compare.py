"""Compare modelled eta at the DART 21418 gauge with the real NOAA/NDBC DART record of 11 March 2011.

    python dart_compare.py [--gauges output_tsunami/gauges.npz] [--name DART21418] [--tmax 120]

Observations: NDBC historical DART file 21418t2011.txt.gz (cached in data/observations/, downloaded once if
missing). Water-column height [m] is de-tided by least squares (constant + drift + M2 S2 N2 K1 O1)
fitted to the pre-earthquake record, so what remains is the tsunami (+ seismic noise in the first
minutes). Time zero = USGS origin time 2011-03-11 05:46:24 UTC.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tohoku import paths                                            # noqa: E402
from tohoku.gauges import detide, load_ndbc_dart                     # noqa: E402


def first_exceed(t, y, thr):
    k = np.nonzero(np.abs(y) > thr)[0]
    return t[k[0]] if k.size else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gauges", default=str(paths.TSUNAMI_OUT / "gauges.npz"))
    ap.add_argument("--name", default="DART21418")
    ap.add_argument("--tmax", type=float, default=None, help="plot/metric window end [min]")
    ap.add_argument("--out", default=str(paths.TSUNAMI_FIGURES / "dart_comparison.png"))
    args = ap.parse_args()

    g = np.load(args.gauges)
    names = list(g["names"])
    if args.name not in names:
        raise SystemExit(f"gauge {args.name} not in {names}")
    tm, em = g["t"], g["eta"][names.index(args.name)]
    tmax = (args.tmax * 60.0) if args.tmax else tm[-1]
    tmax = min(tmax, tm[-1])

    to, ho = load_ndbc_dart()
    eo = detide(to, ho, fit_start=-4 * 86400.0, fit_end=-300.0)
    win = (to >= -1800.0) & (to <= tmax)
    to, eo = to[win], eo[win]

    # metrics on the tsunami window
    thr = 0.1
    ta_o, ta_m = first_exceed(to[to > 0], eo[to > 0], thr), first_exceed(tm, em, thr)
    em_at_obs = np.interp(to, tm, em)
    m = (to >= 0) & (to <= tmax)
    rms = np.sqrt(np.mean((em_at_obs[m] - eo[m]) ** 2))
    rms_obs = np.sqrt(np.mean(eo[m] ** 2))
    ko, km = np.argmax(eo[m]), np.argmax(em[tm <= tmax])
    print(f"{args.name}  (window 0 - {tmax/60:.0f} min after rupture)")
    print(f"  first |eta| > {thr} m : observed {ta_o/60:6.1f} min | model {ta_m/60:6.1f} min")
    print(f"  max crest             : observed {eo[m][ko]:5.2f} m at {to[m][ko]/60:5.1f} min | "
          f"model {em[tm <= tmax][km]:5.2f} m at {tm[tm <= tmax][km]/60:5.1f} min")
    print(f"  max trough            : observed {eo[m].min():5.2f} m | model {em[tm <= tmax].min():5.2f} m")
    print(f"  RMS misfit            : {rms:.2f} m  ({100 * rms / rms_obs:.0f}% of observed RMS {rms_obs:.2f} m)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(to / 60, eo, color="0.25", lw=1.2, label="DART 21418 (NDBC, de-tided)")
    ax.plot(tm / 60, em, color="tab:red", lw=1.6, label="model (shallow water, USGS source)")
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_xlim(-30, tmax / 60)
    ax.set_xlabel("minutes after rupture (05:46:24 UTC)")
    ax.set_ylabel("sea-surface height [m]")
    ax.set_title(f"{args.name}: model vs. observed, 2011 Tohoku tsunami")
    ax.legend(loc="upper right")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
