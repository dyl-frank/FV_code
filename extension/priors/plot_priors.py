"""Plot the Tohoku-Oki Monte Carlo source priors and the seafloor deformation they produce.

Run from anywhere:

    python plot_priors.py                      # PNG files in priors/figures
    python plot_priors.py --format pdf --out paper_figs
    python plot_priors.py --dtopo DIR          # read published max uplift from DIR/*.txydz

Figures
    inputs     input distributions with published values
    derived    slip and centroid depth
    profile    vertical displacement along a section across strike
    maxuplift  maximum uplift: samples against published models
"""
import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tohoku import paths                               # noqa: E402
from tohoku import priors as tp                        # noqa: E402
from tohoku.geo import local_xy, shift                 # noqa: E402
from tohoku.okada import okada_uz                      # noqa: E402

DATA = paths.SOURCE_MODELS                             # published inversion tables

BLUE, ORANGE = "#2a78d6", "#eb6834"          # priors and samples / published values
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

# Maximum uplift [m] of the eight dtopo grids in rjleveque/tohoku2011-paper1 (commit 7134f56):
# Ammon, Caltech, Fujii, GCMT, Gusman, GusmanAU, Hayes, UCSB3. Used when --dtopo is not given.
PUBLISHED_MAX_UZ = [9.54, 7.07, 12.77, 12.44, 16.75, 19.98, 8.98, 16.01]
GSI_WIDTH_KM = (90, 130)                     # GSI uniform-slip fault widths

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "text.color": INK, "axes.titlecolor": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#b0b0b0", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
})


# ---------------------------------------------------------------- published values
def read_csv(name):
    with open(os.path.join(DATA, name)) as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#")))


def number(row, key):
    text = row.get(key) or "nan"             # blank and "nan" both mean not reported
    return float(text)


def finite(values):
    return [v for v in values if np.isfinite(v)]


def published_values():
    models = read_csv("inversion_models_goda2014.csv")
    points = read_csv("point_and_uniform_solutions.csv")
    single_dip = [m for m in models if number(m, "dip_lo_deg") == number(m, "dip_hi_deg")]
    return dict(
        potency=[np.log10(number(m, "length_km") * number(m, "width_km") * 1e6
                          * number(m, "mean_slip_m")) for m in models],
        length=[number(m, "length_km") for m in models],
        width=[number(m, "width_km") for m in models],
        strike=finite(number(r, "strike_deg") for r in models + points),
        dip=finite([number(m, "dip_lo_deg") for m in single_dip]
                   + [number(p, "dip_deg") for p in points]),
        rake=finite(number(r, "rake_deg") for r in models + points),
        variable_dip=[(m["model"], number(m, "dip_lo_deg"), number(m, "dip_hi_deg"))
                      for m in models
                      if number(m, "dip_lo_deg") < number(m, "dip_hi_deg")],
    )


# ---------------------------------------------------------------- figures
def stacked_dots(ax, values):
    """Published values as dots near the x axis; repeats are piled up. Height has no meaning."""
    count, heights = {}, []
    values = sorted(values)
    for v in values:
        key = round(v, 6)
        count[key] = count.get(key, 0) + 1
        heights.append(0.04 + 0.065 * (count[key] - 1))
    ax.plot(values, heights, "o", ms=4.5, color=ORANGE, mec="white", mew=0.6,
            transform=ax.get_xaxis_transform(), clip_on=False, zorder=4, label="published")


def fig_inputs():
    pub = published_values()
    fig, axes = plt.subplots(3, 2, figsize=(7.5, 8.2), layout="constrained")

    ax = axes[0, 0]
    mean, sd = tp.TOHOKU["log10_potency"]
    x = np.linspace(mean - 3.5 * sd, mean + 3.5 * sd, 400)
    pdf = np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    ax.fill_between(x, pdf, color=BLUE, alpha=0.25, lw=0, label="prior")
    ax.plot(x, pdf, color=BLUE, lw=1.6)
    stacked_dots(ax, pub["potency"])
    base = tp.BASE["length"] * tp.BASE["width"] * tp.BASE["slip"]
    ax.axvline(np.log10(base), color=INK, ls="--", lw=1, label="baseline")
    ax.set(title="Potency", xlabel=r"$\log_{10}(P\,/\,\mathrm{m}^3)$", ylim=(0, None))

    panels = [  # axis, title, x label, key, unit scale
        (axes[0, 1], "Length", "L [km]", "length", 1e-3),
        (axes[1, 0], "Width", "W [km]", "width", 1e-3),
        (axes[1, 1], "Strike", "strike [deg]", "strike", 1.0),
        (axes[2, 0], "Dip", "dip [deg]", "dip", 1.0),
        (axes[2, 1], "Rake", "rake [deg]", "rake", 1.0),
    ]
    for ax, title, xlabel, key, scale in panels:
        lo, hi = (v * scale for v in tp.TOHOKU[key])
        height = 1.0 / (hi - lo)
        ax.fill_between([lo, hi], height, color=BLUE, alpha=0.25, lw=0)
        ax.plot([lo, lo, hi, hi], [0, height, height, 0], color=BLUE, lw=1.6)
        stacked_dots(ax, pub[key])
        base_value = tp.BASE[key] * scale
        ax.axvline(base_value, color=INK, ls="--", lw=1)
        ax.set(title=title, xlabel=xlabel, ylim=(0, 1.35 * height))
        ax.margins(x=0.08)

    # extra published information: GSI widths and the variable-dip models
    ax = axes[1, 0]
    ax.axvspan(*GSI_WIDTH_KM, ymax=0.12, color="#9c9c9c", alpha=0.35, lw=0)
    ax.text(np.mean(GSI_WIDTH_KM), 0.15, "GSI", transform=ax.get_xaxis_transform(),
            ha="center", color=MUTED, fontsize=8)
    ax = axes[2, 0]
    for k, (name, lo, hi) in enumerate(pub["variable_dip"]):
        y = 0.81 + 0.11 * k
        ax.plot([lo, hi], [y, y], color=ORANGE, lw=1.5, marker="|", ms=7,
                transform=ax.get_xaxis_transform())
        ax.text(hi, y + 0.02, name.rstrip("0123456789"), ha="right", va="bottom",
                transform=ax.get_xaxis_transform(), color=MUTED, fontsize=8)
    ax.margins(x=0.06)

    for ax in axes[:, 0]:
        ax.set_ylabel("density")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    return fig


def fig_derived(n=200_000):
    s = tp.sample(n, seed=0)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), layout="constrained")
    items = [(s["slip"], "slip S [m]", tp.BASE["slip"]),
             (s["depth"] / 1e3, "centroid depth d [km]", tp.BASE["depth"] / 1e3)]
    for ax, (values, label, base) in zip(axes, items):
        ax.hist(values, bins=70, density=True, histtype="stepfilled", color=BLUE,
                alpha=0.35, label="samples")
        ax.axvline(np.median(values), color=BLUE, lw=1.6, label="median")
        ax.axvline(base, color=INK, ls="--", lw=1, label="baseline")
        ax.set(xlabel=label)
    axes[0].set_ylabel("density")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    return fig


def ensemble(n):
    s = tp.sample(n, seed=1)
    return [{k: v[i] for k, v in s.items()} for i in range(n)]


def uplift(lon, lat, c):
    x, y = local_xy(lon, lat, c["lon"], c["lat"])
    return okada_uz(x, y, c["depth"], c["strike"], c["dip"], c["rake"],
                    c["length"], c["width"], c["slip"])


def fig_profile(samples):
    dist = np.linspace(-120e3, 330e3, 451)   # + is down dip, normal to the baseline strike
    azimuth = tp.BASE["strike"] + 90.0
    lon, lat = shift(tp.TOP_LON, tp.TOP_LAT, azimuth, dist)
    uz = np.array([uplift(lon, lat, c) for c in samples])
    lo, med, hi = np.percentile(uz, [2.5, 50, 97.5], axis=0)

    fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
    km = dist / 1e3
    ax.axhline(0, color="#b0b0b0", lw=0.8)
    ax.fill_between(km, lo, hi, color=BLUE, alpha=0.25, lw=0, label="pointwise 95% interval")
    ax.plot(km, med, color=BLUE, lw=2, label="pointwise median")
    ax.plot(km, uplift(lon, lat, tp.BASE), color=INK, ls="--", lw=1.4, label="baseline")
    ax.set(xlabel=f"distance from up-dip edge anchor toward {azimuth:.0f}° (down dip) [km]",
           ylabel="vertical displacement [m]", xlim=(km[0], km[-1]))
    ax.legend(loc="upper right")
    return fig


def published_max_uplift(dtopo):
    if dtopo is None:
        return PUBLISHED_MAX_UZ
    files = sorted(glob.glob(os.path.join(dtopo, "*.txydz")))
    if not files:
        raise SystemExit(f"no *.txydz files in {dtopo}")
    out = []
    for f in files:
        a = np.loadtxt(f)                    # columns: t, lon, lat, dz
        out.append(a[a[:, 0] == a[:, 0].max(), 3].max())
    return out


def fig_max_uplift(samples, published):
    lon, lat = np.meshgrid(np.arange(135, 150.001, 0.05), np.arange(30, 45.001, 0.05))
    peak = np.array([uplift(lon, lat, c).max() for c in samples])
    base = uplift(lon, lat, tp.BASE).max()
    q = np.percentile(peak, [2.5, 50, 97.5])
    print(f"max uplift [m]: median {q[1]:.2f}, 95% {q[0]:.2f} to {q[2]:.2f}; "
          f"baseline {base:.2f}; published {min(published):.2f} to {max(published):.2f}")

    fig, ax = plt.subplots(figsize=(7.5, 3.2), layout="constrained")
    top = max(peak.max(), max(published), base)
    ax.hist(peak, bins=np.arange(2, top + 0.75, 0.75), density=True, histtype="stepfilled",
            color=BLUE, alpha=0.35, label=f"{len(samples)} samples")
    ax.plot(published, np.full(len(published), 0.05), "D", ms=6, color=ORANGE, mec="white",
            mew=0.6, transform=ax.get_xaxis_transform(), zorder=4,
            label=f"{len(published)} published models")
    ax.axvline(base, color=INK, ls="--", lw=1, label="baseline")
    ax.set(xlabel="maximum uplift over the grid [m]", ylabel="density")
    ax.legend(loc="upper right")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=str(paths.PRIORS_FIGURES), help="output folder (default: priors/figures)")
    p.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    p.add_argument("--n", type=int, default=500, help="ensemble size for deformation plots")
    p.add_argument("--dtopo", help="folder of published *.txydz grids")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def save(fig, name):
        path = os.path.join(args.out, f"{name}.{args.format}")
        fig.savefig(path)
        plt.close(fig)
        print("wrote", path)

    published = published_max_uplift(args.dtopo)
    save(fig_inputs(), "inputs")
    save(fig_derived(), "derived")
    samples = ensemble(args.n)
    save(fig_profile(samples), "profile")
    save(fig_max_uplift(samples, published), "maxuplift")


if __name__ == "__main__":
    main()
