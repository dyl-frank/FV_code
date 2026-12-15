"""Compare modelled eta at the DART buoys with the observed 2011 Tohoku records, each next to a location map.

    python dart_compare.py [--run output_tsunami] [--tmax 120] [--out figures/dart_comparison.png]

Observations: the de-tided DART records listed in data/observations/gauges.csv, read with
tohoku.gauges.load_observed. Only DART gauges recorded in the run (and with an observation) are plotted.
Titles give the station water depth (data/observations/dart_stations.csv) and the model depth at
the nearest grid cell. Maps: model bathymetry (geometry.npz) with the initial sea surface of the run (first frame of
solution.npz) as uplift/subsidence patches. Time zero = USGS origin time 2011-03-11 05:46:24 UTC.
"""
import argparse
import csv
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tohoku import paths                                            # noqa: E402
from tohoku.constants import EPICENTER                              # noqa: E402
from tohoku.gauges import gauge_kind, load_observed                  # noqa: E402

PATCH_M = 0.5        # |initial eta| above this is drawn as the source patch [m]


def first_exceed(t, y, thr):
    k = np.nonzero(np.abs(y) > thr)[0]
    return t[k[0]] if k.size else np.nan


def print_metrics(name, tm, em, to, eo, tmax, thr=0.1):
    """Arrival, extrema and RMS misfit of model vs. observation on 0 <= t <= tmax."""
    m = (to >= 0) & (to <= tmax)
    mm = tm <= tmax
    if not m.any():
        print(f"{name}: no observations in window")
        return
    ta_o, ta_m = first_exceed(to[m], eo[m], thr), first_exceed(tm[mm], em[mm], thr)
    em_at_obs = np.interp(to[m], tm, em)
    rms = np.sqrt(np.mean((em_at_obs - eo[m]) ** 2))
    rms_obs = np.sqrt(np.mean(eo[m] ** 2))
    ko, km = np.argmax(eo[m]), np.argmax(em[mm])
    print(f"{name}  (window 0 - {tmax/60:.0f} min after rupture)")
    print(f"  first |eta| > {thr} m : observed {ta_o/60:6.1f} min | model {ta_m/60:6.1f} min")
    print(f"  max crest             : observed {eo[m][ko]:5.2f} m at {to[m][ko]/60:5.1f} min | "
          f"model {em[mm][km]:5.2f} m at {tm[mm][km]/60:5.1f} min")
    print(f"  max trough            : observed {eo[m].min():5.2f} m | model {em[mm].min():5.2f} m")
    print(f"  RMS misfit            : {rms:.2f} m  ({100 * rms / rms_obs:.0f}% of observed RMS {rms_obs:.2f} m)")


def first_frame(npz_path, key):
    """arr[0] of array `key` in an .npz, read without loading the whole array."""
    with zipfile.ZipFile(npz_path) as z, z.open(key + ".npy") as f:
        version = np.lib.format.read_magic(f)
        read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                       else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read_header(f)
        if fortran:
            raise ValueError(f"{key} is Fortran-ordered")
        n = int(np.prod(shape[1:]))
        return np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype).reshape(shape[1:])


def station_depths(path=paths.OBSERVATIONS / "dart_stations.csv"):
    """{DARTxxxxx: nominal water depth [m]} from the NOAA station list."""
    with open(path) as f:
        rows = csv.DictReader(r for r in f if not r.startswith("#"))
        return {f"DART{r['station']}": float(r["water_depth_m"]) for r in rows}


def model_depth(geo, lon, lat):
    """Model water depth [m] at the grid cell nearest to (lon, lat)."""
    d2 = ((geo["LON"] - lon) * np.cos(np.radians(lat))) ** 2 + (geo["LAT"] - lat) ** 2
    return -float(geo["elev"].flat[np.argmin(d2)])


def draw_map(ax, geo, eta0, gauges, this):
    """Bathymetry + coast, initial-tsunami patches, all DART gauges with `this` highlighted."""
    lon, lat, elev = geo["LON"], geo["LAT"], geo["elev"]
    im = ax.pcolormesh(lon, lat, np.ma.masked_where(elev >= 0, -elev), cmap="Blues", vmin=-2000, vmax=9000,
                       shading="auto", rasterized=True)
    ax.pcolormesh(lon, lat, np.ma.masked_where(elev < 0, elev), cmap="Greys", vmin=-3000, vmax=6000,
                  shading="auto", rasterized=True)
    ax.contour(lon, lat, elev, [0], colors="0.3", linewidths=0.4)
    ax.contourf(lon, lat, eta0, [PATCH_M, np.inf], colors="tab:red", alpha=0.6)
    ax.contourf(lon, lat, eta0, [-np.inf, -PATCH_M], colors="tab:blue", alpha=0.6)
    ax.contour(lon, lat, eta0, [-PATCH_M, PATCH_M], colors="k", linewidths=0.4)
    ax.plot(*EPICENTER, "*", ms=10, mfc="k", mec="white", mew=0.6, zorder=5)
    for name, (glon, glat) in gauges.items():
        hit = name == this
        ax.plot(glon, glat, "D", ms=8 if hit else 5, mfc="gold" if hit else "white", mec="k",
                mew=0.8, zorder=6)
        if hit:
            ax.annotate(f"DART {name[4:]}", (glon, glat), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8, zorder=7)
    ax.set_xlim(lon.min(), lon.max()); ax.set_ylim(lat.min(), lat.max())
    ax.set_aspect(1 / np.cos(np.radians(lat.mean())))
    ax.tick_params(labelsize=7)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(paths.TSUNAMI_OUT),
                    help="run folder with gauges.npz, geometry.npz and solution.npz")
    ap.add_argument("--tmax", type=float, default=None, help="plot/metric window end [min]")
    ap.add_argument("--out", default=str(paths.TSUNAMI_FIGURES / "dart_comparison.png"))
    args = ap.parse_args()
    run = Path(args.run)

    g = np.load(run / "gauges.npz")
    names = [str(n) for n in g["names"]]
    tm = g["t"]
    tmax = min((args.tmax * 60.0) if args.tmax else tm[-1], tm[-1])
    obs = load_observed(names, tmax)
    darts = [n for n in names if gauge_kind(n) == "DART" and n in obs]
    if not darts:
        raise SystemExit("no DART gauge in the run has an observed record")
    gpos = {n: (float(g["lon"][names.index(n)]), float(g["lat"][names.index(n)])) for n in darts}
    for name in darts:
        print_metrics(name, tm, g["eta"][names.index(name)], *obs[name], tmax)

    geo = np.load(run / "geometry.npz")
    eta0 = first_frame(run / "solution.npz", "f_eta").reshape(geo["LON"].shape)
    eta0 = np.where(geo["ocean"], eta0, 0.0)
    depth_obs = station_depths()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(len(darts), 2, figsize=(13, 3.6 * len(darts)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[2.3, 1]), layout="constrained")
    for (ax, mx), name in zip(axes, darts):
        to, eo = obs[name]
        ax.plot(to / 60, eo, color="0.25", lw=1.0, label="observed (DART bottom-pressure buoy, de-tided)")
        ax.plot(tm / 60, g["eta"][names.index(name)], color="tab:red", lw=1.4,
                label="model (shallow water, USGS source)")
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set_xlim(0, tmax / 60)
        ax.set_ylabel("sea-surface height [m]")
        depth = f"model depth {model_depth(geo, *gpos[name]):,.0f} m"
        if name in depth_obs:
            depth = f"station depth {depth_obs[name]:,.0f} m, " + depth
        ax.set_title(f"DART {name[4:]}  ({depth})", loc="left", fontsize=10)
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        im = draw_map(mx, geo, eta0, gpos, name)
        cb = fig.colorbar(im, ax=mx, shrink=0.85, pad=0.02)
        cb.set_label("ocean depth [m]", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        cb.ax.set_ylim(0, 9000)
    axes[-1, 0].set_xlabel("minutes after rupture (05:46:24 UTC)")
    axes[-1, 1].set_xlabel("longitude [°E]", fontsize=8)
    for mx in axes[:, 1]:
        mx.set_ylabel("latitude [°N]", fontsize=8)
    axes[0, 1].legend(handles=[Patch(color="tab:red", alpha=0.6, label=f"initial uplift > {PATCH_M} m"),
                               Patch(color="tab:blue", alpha=0.6, label=f"initial subsidence > {PATCH_M} m")],
                      loc="lower right", fontsize=7, framealpha=0.85)
    fig.suptitle("DART buoys: model vs. observed, 2011 Tohoku tsunami")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
