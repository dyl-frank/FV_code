"""Map of the tsunami gauges (tohoku.gauges.gauge_table) on ETOPO bathymetry.

    python plot_gauges.py [--out tsunami/figures/gauge_map.png]     (.pdf works too)

(a) whole region: model domain (and the earlier, smaller domain), epicenter, every gauge;
(b) zoom on the Tohoku coast, where the NOWPHAS buoys and the virtual gauges are close together.
Colour and marker shape give the kind of gauge; a black ring marks the gauges of the
deterministic run (tsunami.py); hollow markers are outside the model domain (not simulated).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tohoku import paths                                                    # noqa: E402
from tohoku.bathymetry import load_etopo_overview                           # noqa: E402
from tohoku.constants import DOMAIN, EPICENTER, LEGACY_DOMAIN               # noqa: E402
from tohoku.gauges import GAUGE_KINDS, KIND_LABELS, gauge_table             # noqa: E402

MAP = (135.0, 160.0, 29.0, 48.0)            # lon_min, lon_max, lat_min, lat_max of panel (a)
ZOOM = (140.4, 143.6, 35.9, 40.6)           # panel (b)

# categorical slots 1-3 of the reference palette (fixed order), plus a marker shape per kind
STYLE = {"DART": ("#257de0", "D"), "NOWPHAS": ("#f47230", "^"), "virtual": ("#00b894", "o")}
INK, MUTED, LAND, COAST = "#191919", "#666666", "#e4e1da", "#4d4d4d"


def short(name):
    if name.startswith("DART"):
        return "DART " + name[4:]
    if name.startswith("NOWPHAS"):
        code, place = name.split("_", 2)[1:]
        return f"{code} {place.replace('_', ' ')}"
    return name.replace("offshore_", "off ").replace("_", " ")


def draw_base(ax, lon, lat, z, extent):
    import matplotlib.colors as mcolors
    ocean = np.ma.masked_where(z >= 0, -z)
    depth_cmap = mcolors.LinearSegmentedColormap.from_list("depth", ["#eef3f8", "#9fb6cc", "#3f5f80"])
    im = ax.pcolormesh(lon, lat, ocean, cmap=depth_cmap, vmin=0, vmax=9000, shading="auto", rasterized=True)
    ax.pcolormesh(lon, lat, np.ma.masked_where(z < 0, z), cmap=mcolors.ListedColormap([LAND]),
                  shading="auto", rasterized=True)
    ax.contour(lon, lat, z, [0], colors=COAST, linewidths=0.5)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(1 / np.cos(np.radians(0.5 * (extent[2] + extent[3]))))
    ax.set_xlabel("longitude [°E]", color=MUTED); ax.set_ylabel("latitude [°N]", color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color("#b0b0b0")
    return im


def box(ax, b, **kw):
    lo0, lo1, la0, la1 = b
    ax.plot([lo0, lo1, lo1, lo0, lo0], [la0, la0, la1, la1, la0], **kw)


def draw_gauges(ax, table, labels, ms=7):
    for g in table:
        color, marker = STYLE[g["kind"]]
        if g["deterministic"]:
            ax.plot(g["lon"], g["lat"], "o", ms=ms * 2.1, mfc="none", mec=INK, mew=1.3, zorder=5)
        ax.plot(g["lon"], g["lat"], marker, ms=ms, mfc=color if g["in_domain"] else "white",
                mec=color if not g["in_domain"] else "white", mew=1.6 if not g["in_domain"] else 0.8, zorder=6)
        if g["name"] in labels:
            dx, dy, ha = labels[g["name"]]
            text = short(g["name"]) + ("" if g["in_domain"] else "\n(outside domain)")
            ax.annotate(text, (g["lon"], g["lat"]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", fontsize=7.5, color=INK, zorder=7,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=4)
                        if abs(dx) + abs(dy) > 14 else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(paths.TSUNAMI_FIGURES / "gauge_map.png"))
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.titlecolor": INK})

    table = gauge_table()
    lon, lat, z = load_etopo_overview(*MAP, step=4)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 6.4), gridspec_kw=dict(width_ratios=[1.45, 1]),
                               layout="constrained")

    # ---- (a) whole region
    im = draw_base(a, lon, lat, z, MAP)
    box(a, DOMAIN, color=INK, lw=1.4, zorder=4)
    box(a, LEGACY_DOMAIN, color=MUTED, lw=1.0, ls="--", zorder=4)
    box(a, ZOOM, color=INK, lw=0.8, ls=":", zorder=4)
    a.text(DOMAIN[1] - 0.2, DOMAIN[3] - 0.25, "model domain", ha="right", va="top", fontsize=8, color=INK)
    a.text(LEGACY_DOMAIN[1] - 0.2, LEGACY_DOMAIN[2] + 0.25, "earlier domain", ha="right", va="bottom",
           fontsize=8, color=MUTED)
    a.text(ZOOM[0] + 0.1, ZOOM[3] + 0.15, "(b)", fontsize=8, color=INK)
    a.plot(*EPICENTER, "*", ms=14, mfc=INK, mec="white", mew=0.8, zorder=6)
    far = {"DART21418": (8, 10, "left"), "DART21401": (8, 8, "left"), "DART21413": (-8, 0, "right"),
           "DART21419": (9, 0, "left"), "offshore_Hokkaido": (8, -6, "left")}
    draw_gauges(a, table, far, ms=7)
    a.set_title("(a) Gauges and model domain", loc="left", fontsize=10)

    # ---- (b) Tohoku coast
    sel = (lon >= ZOOM[0] - 0.2) & (lon <= ZOOM[1] + 0.2)
    sely = (lat >= ZOOM[2] - 0.2) & (lat <= ZOOM[3] + 0.2)
    draw_base(b, lon[sel], lat[sely], z[np.ix_(sely, sel)], ZOOM)
    b.plot(*EPICENTER, "*", ms=16, mfc=INK, mec="white", mew=0.8, zorder=6)
    b.annotate("epicenter", EPICENTER, xytext=(-8, -14), textcoords="offset points", ha="right", fontsize=7.5, color=INK)
    coast = {"NOWPHAS_807_North_Iwate": (34, 6, "left"), "NOWPHAS_804_Central_Iwate": (46, 14, "left"),
             "offshore_Iwate": (40, -2, "left"), "NOWPHAS_802_South_Iwate": (34, -16, "left"),
             "NOWPHAS_803_North_Miyagi": (30, -6, "left"), "offshore_Miyagi": (-14, 16, "right"),
             "offshore_Sendai": (14, 10, "left"), "Fukushima_NPP": (17, 0, "left"),
             "NOWPHAS_806_Fukushima": (10, 0, "left"), "offshore_Ibaraki": (10, 0, "left")}
    draw_gauges(b, table, coast, ms=8)
    b.set_title("(b) Tohoku coast", loc="left", fontsize=10)

    # ---- legend and depth scale
    handles = [Line2D([], [], ls="", marker=STYLE[k][1], ms=8, mfc=STYLE[k][0], mec="white", label=KIND_LABELS[k])
               for k in GAUGE_KINDS]
    handles += [Line2D([], [], ls="", marker="o", ms=14, mfc="none", mec=INK, mew=1.3, label="recorded by the deterministic run"),
                Line2D([], [], ls="", marker="D", ms=7, mfc="white", mec=STYLE["DART"][0], mew=1.6, label="outside the model domain"),
                Line2D([], [], ls="", marker="*", ms=13, mfc=INK, mec="white", label="epicenter (USGS)")]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=8.5)
    cb = fig.colorbar(im, ax=b, shrink=0.7, pad=0.02)
    cb.set_label("ocean depth [m]", color=MUTED); cb.ax.tick_params(colors=MUTED, labelsize=8); cb.outline.set_visible(False)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
