"""Part 2's TS1 plots and tables applied to Part 3 second-order results.

    python post_processing_utilities/part3/plot_ts1.py [T1 T2 ...]
"""
import argparse
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import ts1_cases as cases

DATA, FIG, TAB = cases.DATA, cases.FIG, cases.TAB

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "legend.fontsize": 8,
                     "savefig.dpi": 220, "lines.linewidth": 1.1, "figure.constrained_layout.use": True})
VAR = {"q": r"$q$", "rho": r"$\rho$", "rho_v": r"$\rho v$", "rho_E": r"$\rho E$",
       "rho_v1": r"$\rho v_1$", "rho_v2": r"$\rho v_2$"}


def load(name):
    with open(DATA / f"{name}.pkl", "rb") as fh:
        return pickle.load(fh)


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def colors(n):
    return plt.cm.viridis(np.linspace(0.85, 0.15, n))


def sci(v):
    if v == 0:
        return "0"
    m, e = f"{v:.2e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def table(name, spec, header, rows):
    body = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", header + r" \\", r"\midrule"]
    body += [r if r == r"\midrule" else " & ".join(r) + r" \\" for r in rows]
    body += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(body) + "\n")


def to_grid(x, values):
    """Cell values on a (possibly holed) uniform 2D grid -> (xs, ys, array with NaN holes)."""
    xs, ix = np.unique(np.round(x[0], 9), return_inverse=True)
    ys, iy = np.unique(np.round(x[1], 9), return_inverse=True)
    out = np.full((ys.size, xs.size), np.nan)
    out[iy, ix] = values
    return xs, ys, out


def image(ax, x, values, vmin=None, vmax=None, cmap="viridis", contours=0):
    xs, ys, a = to_grid(x, values)
    hx, hy = xs[1] - xs[0], ys[1] - ys[0]
    ext = (xs[0] - hx / 2, xs[-1] + hx / 2, ys[0] - hy / 2, ys[-1] + hy / 2)
    im = ax.imshow(a, origin="lower", extent=ext, vmin=vmin, vmax=vmax, cmap=cmap,
                   interpolation="nearest", aspect="equal")
    if contours:
        ax.contour(xs, ys, np.ma.masked_invalid(a), levels=np.linspace(vmin, vmax, contours),
                   colors="k", linewidths=0.35)
    ax.grid(False)
    ax.set(xlabel="$x_1$", ylabel="$x_2$")
    return im


# ====================================================================
# TS1
# ====================================================================
def report_suffix(ts1):
    return "" if list(ts1) == list(cases.TS1) else "_" + "_".join(ts1)


def convergence_tables(ts1):
    summary = []
    smooth = {"T1": "smooth", "T2": "discont.", "T3": "smooth", "T4": "smooth", "T8": "discont.",
              "T10": "discont.", "T14": "discont.", "T16": "smooth"}
    for name, res in ts1.items():
        rows = []
        for i, var in enumerate(res["var_names"]):
            if rows:
                rows.append(r"\midrule")
            for j, n in enumerate(res["n"]):
                cells = [VAR[var] if j == 0 else "",
                         rf"${n}\times{int(round(0.7 * n))}$" if name == "T16" else
                         (rf"${n}^2$" if name == "T4" else str(n)), sci(res["h"][j])]
                for k in ("L1", "L2", "Linf"):
                    cells += [sci(res["errors"][k][j, i]),
                              "--" if j == 0 else f"{res['order'][k][j - 1, i]:.2f}"]
                rows.append(cells)
            summary.append([name if i == 0 else "", smooth[name] if i == 0 else "", VAR[var],
                            *(f"{res['order'][k][-1, i]:.2f}" for k in ("L1", "L2", "Linf")),
                            f"{res['fit']['L1'][i]:.2f}"])
        table(f"conv_{name}", "llc" + "cr" * 3,
              r"var. & mesh & $h$ & $\|e\|_1$ & $p_1$ & $\|e\|_2$ & $p_2$ & $\|e\|_\infty$ & $p_\infty$", rows)
    table("conv_summary" + report_suffix(ts1), "lllrrrr",
          r"test & solution & var. & $p_1$ & $p_2$ & $p_\infty$ & $p_1$ (fit, all levels)", summary)


def convergence_figure(ts1):
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    for ax, (name, res) in zip(axes.flat, ts1.items()):
        h = res["h"]
        for k, m in zip(("L1", "L2", "Linf"), "osd"):
            ax.loglog(h, res["errors"][k][:, 0], m + "-", ms=3.5,
                      label={"L1": "$L^1$", "L2": "$L^2$", "Linf": r"$L^\infty$"}[k])
        e0 = res["errors"]["L1"][-1, 0]
        ax.loglog(h, 0.5 * e0 * (h / h[-1]) ** 2, "k--", lw=0.8, label="slope 2")
        ax.loglog(h, 0.5 * e0 * (h / h[-1]) ** 0.5, "k:", lw=0.8, label="slope 1/2")
        ax.set(title=f"{name} ({VAR[res['var_names'][0]]})", xlabel="$h$", ylabel="error")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0), numticks=8))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    for ax in list(axes.flat)[len(ts1):]:
        ax.set_visible(False)
    axes[0, 0].legend()
    savefig(fig, "ts1_convergence" + report_suffix(ts1))


def snapshots_1d(ts1, name, labels, convert, xlim, T, picks=None):
    """Overlay refinement levels and the exact solution; convert(Q) -> list of fields."""
    res, mod = ts1[name], cases.ts1_module(name)
    picks = picks or list(range(len(res["n"])))[::2] + [len(res["n"]) - 1]
    picks = sorted(set(picks))
    xe = np.linspace(*xlim, 4001)
    exact = convert(np.atleast_2d(mod.exact(T, xe)))
    fig, axes = plt.subplots(1, len(labels), figsize=(max(7.5, 3.7 * len(labels)), 3.0), squeeze=False)
    for i, (ax, lab) in enumerate(zip(axes[0], labels)):
        ax.plot(xe, exact[i], "k-", lw=1.0, label="exact")
        for j, c in zip(picks, colors(len(picks))):
            ax.plot(res["x"][j][0], convert(res["Q"][j])[i], color=c, label=f"n = {res['n'][j]}")
        ax.set(xlabel="$x$", ylabel=lab, xlim=xlim, title=f"{name}, t = {T:g}")
    axes[0, -1].legend()
    savefig(fig, f"{name}_snapshot")


def t8_figure():
    snap = load("snap_T8")
    mod = cases.ts1_module("T8")
    xe = np.linspace(-1, 1, 4001)

    def exact(t):
        if t <= 0.8:
            return mod.exact(t, xe)
        xs = -0.2 + np.sqrt(0.8 * t)                     # shock inside the rarefaction, t > t*
        return np.where((xe > -0.2) & (xe < xs), (xe + 0.2) / t, 0.0)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0), sharey=True)
    for k, (ax, t) in enumerate(zip(axes, (0.4, 0.8, 1.0))):
        ax.plot(xe, exact(t), "k-", label="exact")
        for (n, s), c in zip(snap.items(), colors(len(snap))):
            ax.plot(s["x"], s["Q"][k + 1, 0], color=c, label=f"n = {n}")
        ax.set(title=f"T8, t = {t:g}", xlabel="$x$")
    axes[0].set_ylabel("$q$")
    axes[0].legend()
    savefig(fig, "T8_snapshot")


def snapshot_2d(ts1, name, T, line_y, label):
    res = ts1[name]
    x, Q, Qe = res["x"][-1], res["Q"][-1][0], res["Q_exact"][-1][0]
    fig = plt.figure(figsize=(11, 5.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    lo, hi = Qe.min(), Qe.max()
    for k, (data, title, kw) in enumerate((
            (Q, "numerical (finest)", dict(vmin=lo, vmax=hi)), (Qe, "exact", dict(vmin=lo, vmax=hi)),
            (Q - Qe, "error", dict(cmap="RdBu_r", vmin=-np.abs(Q - Qe).max(), vmax=np.abs(Q - Qe).max())))):
        ax = fig.add_subplot(gs[0, k])
        fig.colorbar(image(ax, x, data, **kw), ax=ax, shrink=0.85)
        ax.set_title(f"{name} {label} {title}\nt = {T:.4g}")
    ax = fig.add_subplot(gs[1, :])
    for j, c in zip(range(len(res["n"])), colors(len(res["n"]))):
        xs, ys, a = to_grid(res["x"][j], res["Q"][j][0])
        # linear interpolation in x2 to the cut line, so every level is cut at the same place
        ax.plot(xs, [np.interp(line_y, ys, a[:, i]) for i in range(xs.size)], color=c,
                label=f"$n_1$ = {res['n'][j]}")
    xs = np.linspace(res["x"][-1][0].min(), res["x"][-1][0].max(), 1000)
    ax.plot(xs, np.atleast_2d(cases.ts1_module(name).exact(T, xs, np.full_like(xs, line_y)))[0],
            "k-", label="exact")
    ax.set(xlabel="$x_1$", ylabel=label, title=f"cut along $x_2$ = {line_y:g}")
    ax.legend(ncol=2)
    savefig(fig, f"{name}_snapshot")



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args(argv)
    unknown = set(args.cases) - cases.TS1.keys()
    if unknown:
        parser.error(f"Unknown cases: {', '.join(sorted(unknown))}")
    selected = list(dict.fromkeys(args.cases)) or list(cases.TS1)
    for folder in (FIG, TAB):
        folder.mkdir(parents=True, exist_ok=True)
    ts1 = {name: load(f"ts1_{name}") for name in selected}
    for name, res in ts1.items():
        if res.get("p") != 2 or res["failed_levels"]:
            raise ValueError(f"{name}: missing p=2 metadata or failed simulation levels")
    convergence_tables(ts1)
    convergence_figure(ts1)
    one = lambda Q: [Q[0]]
    for name, bounds, T in (("T1", (0, 1), 1.0), ("T2", (-1, 1), 2.0),
                             ("T3", (0, 1), 1.0)):
        if name in ts1:
            snapshots_1d(ts1, name, ["$q$"], one, bounds, T)
    if "T8" in ts1:
        t8_figure()
    if "T10" in ts1:
        snapshots_1d(ts1, "T10", ["$H$", "$v$"], lambda Q: [Q[0], Q[1] / Q[0]], (-5, 5), 2.0)
    if "T14" in ts1:
        gas = lambda Q: [Q[0], Q[1] / Q[0], 0.4 * (Q[2] - 0.5 * Q[1] ** 2 / Q[0])]
        snapshots_1d(ts1, "T14", [r"$\rho$", "$v$", "$P$"], gas, (0, 1), 0.2)
    if "T4" in ts1:
        snapshot_2d(ts1, "T4", 6 * np.sqrt(2), 0.0, "$q$")
    if "T16" in ts1:
        snapshot_2d(ts1, "T16", 5 * np.sqrt(5), 10.0, r"$\rho$")
    print(f"Figures: {FIG}\nTables: {TAB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
