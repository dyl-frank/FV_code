"""Build every figure and table of Section 5.2 from the results of run.py.

    python post_processing_utilities/part2/run.py
    python post_processing_utilities/part2/make_report.py

Writes into docs/final_report/figures/part2 and docs/final_report/tables/part2.
"""
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import cases
import nozzle_exact
from convergence import fitted_order, observed_order, periodic_wrap

HERE = Path(__file__).resolve().parent
ROOT = cases.ROOT
DATA = HERE / "data"
FIG = ROOT / "docs" / "final_report" / "figures" / "part2"
TAB = ROOT / "docs" / "final_report" / "tables" / "part2"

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
def pair(values):
    """Errors of the two Riemann solvers with a common power of ten."""
    exp = int(np.floor(np.log10(values[0])))
    return rf"$({'/'.join(f'{v / 10.0 ** exp:.2f}' for v in values)})\,10^{{{exp}}}$"


def solver_header(ncols, what):
    names = r"\,/\,".join(cases.SOLVERS.values())
    return rf"\multicolumn{{{ncols}}}{{c}}{{{what}: {names}}} \\" + "\n\\midrule\n"


def convergence_tables(ts1):
    """ts1: test -> solver -> study."""
    summary = []
    smooth = {"T1": "smooth", "T2": "discont.", "T3": "smooth", "T4": "smooth", "T8": "discont.",
              "T10": "discont.", "T14": "discont.", "T16": "smooth"}
    for name, res in ts1.items():
        ref, rows = next(iter(res.values())), []

        def orders(k, j, i):
            return " / ".join(f"{res[s]['order'][k][j, i]:.2f}" for s in cases.SOLVERS)

        for i, var in enumerate(ref["var_names"]):
            if rows:
                rows.append(r"\midrule")
            for j, n in enumerate(ref["n"]):
                cells = [VAR[var] if j == 0 else "",
                         rf"${n}\times{int(round(0.7 * n))}$" if name == "T16" else
                         (rf"${n}^2$" if name == "T4" else str(n)), sci(ref["h"][j])]
                for k in ("L1", "L2", "Linf"):
                    cells += [pair([res[s]["errors"][k][j, i] for s in cases.SOLVERS]),
                              "--" if j == 0 else orders(k, j - 1, i)]
                rows.append(cells)
            summary.append([name if i == 0 else "", smooth[name] if i == 0 else "", VAR[var],
                            *(orders(k, -1, i) for k in ("L1", "L2", "Linf")),
                            " / ".join(f"{res[s]['fit']['L1'][i]:.2f}" for s in cases.SOLVERS)])
        table(f"conv_{name}", "llc" + "cc" * 3,
              solver_header(9, "errors and orders") +
              r"var. & mesh & $h$ & $\|e\|_1$ & $p_1$ & $\|e\|_2$ & $p_2$ & $\|e\|_\infty$ & $p_\infty$",
              rows)
    table("conv_summary", "lllcccc",
          solver_header(7, "orders") +
          r"test & solution & var. & $p_1$ & $p_2$ & $p_\infty$ & $p_1$ (fit, all levels)", summary)


def convergence_figure(ts1):
    """Colour: error norm; line type: Riemann solver."""
    style = {"rusanov": dict(ls="-", marker="o", lw=2.4, ms=4.5),     # wider, so that it stays
             "hll": dict(ls="--", marker="s", lw=1.4, ms=3.0)}        # visible where they coincide
    norms = {"L1": ("$L^1$", "C0"), "L2": ("$L^2$", "C1"), "Linf": (r"$L^\infty$", "C2")}
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.0))
    for ax, (name, res) in zip(axes.flat, ts1.items()):
        for s in cases.SOLVERS:
            for k, (_, c) in norms.items():
                ax.loglog(res[s]["h"], res[s]["errors"][k][:, 0], color=c, **style[s])
        ref = res[cases.TS1_FLUX[name]]
        h, e0 = ref["h"], ref["errors"]["L1"][-1, 0]
        ax.loglog(h, 0.5 * e0 * (h / h[-1]), color="0.35", ls="-.", lw=0.8)
        ax.loglog(h, 0.5 * e0 * (h / h[-1]) ** 0.5, color="0.35", ls=":", lw=0.8)
        ax.set(title=f"{name} ({VAR[ref['var_names'][0]]})", xlabel="$h$", ylabel="error")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0), numticks=8))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    line = plt.Line2D
    handles = [line([], [], color="k", label=lab, **style[s]) for s, lab in cases.SOLVERS.items()]
    handles += [line([], [], color=c, label=lab) for lab, c in norms.values()]
    handles += [line([], [], color="0.35", ls="-.", label="slope 1"),
                line([], [], color="0.35", ls=":", label="slope 1/2")]
    fig.legend(handles=handles, loc="outside lower center", ncol=7)
    savefig(fig, "ts1_convergence")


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


def with_fine_t16(ts1):
    """ts1 with the extra T16 grids of fine.py appended (errors only; snapshots unchanged). Only
    the grids that exist for every solver are added."""
    paths = {s: DATA / f"t16_fine_{s}.pkl" for s in cases.SOLVERS}
    if not all(p.exists() for p in paths.values()):
        return ts1
    extra = {s: load(p.stem) for s, p in paths.items()}
    count = min(len(e["n"]) for e in extra.values())
    out = {}
    for s, e in extra.items():
        res = dict(ts1["T16"][s])
        res["n"] = list(res["n"]) + e["n"][:count]
        res["h"] = np.concatenate([res["h"], e["h"][:count]])
        res["errors"] = {k: np.vstack([v, e["errors"][k][:count]]) for k, v in res["errors"].items()}
        res["order"] = {k: observed_order(v, res["h"]) for k, v in res["errors"].items()}
        res["fit"] = {k: np.array([fitted_order(v[:, i], res["h"]) for i in range(v.shape[1])])
                      for k, v in res["errors"].items()}
        out[s] = res
    return {**ts1, "T16": out}


def ts1_all():
    both = {k: {s: load(f"ts1_{k}_{s}") for s in cases.SOLVERS} for k in cases.TS1}
    fine = with_fine_t16(both)
    convergence_tables(fine)
    convergence_figure(fine)
    ts1 = {k: both[k][cases.TS1_FLUX[k]] for k in cases.TS1}     # solutions of the scripts' solver
    one = lambda Q: [Q[0]]
    snapshots_1d(ts1, "T1", ["$q$"], one, (0, 1), 1.0)
    snapshots_1d(ts1, "T2", ["$q$"], one, (-1, 1), 2.0)
    snapshots_1d(ts1, "T3", ["$q$"], one, (0, 1), 1.0)
    t8_figure()
    snapshots_1d(ts1, "T10", ["$H$", "$v$"], lambda Q: [Q[0] / 1.0, Q[1] / Q[0]], (-5, 5), 2.0)
    gas = lambda Q: [Q[0], Q[1] / Q[0], 0.4 * (Q[2] - 0.5 * Q[1] ** 2 / Q[0])]
    snapshots_1d(ts1, "T14", [r"$\rho$", "$v$", "$P$"], gas, (0, 1), 0.2)
    snapshot_2d(ts1, "T4", 6 * np.sqrt(2), 0.0, "$q$")
    snapshot_2d(ts1, "T16", 5 * np.sqrt(5), 10.0, r"$\rho$")


# ====================================================================
# TS2
# ====================================================================
def restrict(fine, coarse, row=0):
    """Volume average of a fine-level field onto the nested coarse cells."""
    xf, xc = fine["x"], coarse["x"]
    d = xc.shape[0]
    # mean spacing: the smallest difference of rounded centres drifts on very fine grids
    h = [np.ptp(xc[k]) / (np.unique(np.round(xc[k], 9)).size - 1) for k in range(d)]
    origin = [xc[k].min() - h[k] / 2 for k in range(d)]
    key = lambda x: np.stack([np.floor((x[k] - origin[k]) / h[k]).astype(int) for k in range(d)])
    kc, kf = key(xc), key(xf)
    shape = tuple(kc.max(axis=1) + 1)
    ic, jf = np.ravel_multi_index(kc, shape), np.ravel_multi_index(kf, shape)
    size = int(np.prod(shape))
    num = np.bincount(jf, weights=fine["Q"][-1, row] * fine["V"], minlength=size)
    den = np.bincount(jf, weights=fine["V"], minlength=size)
    return num[ic] / den[ic]


def mesh_label(name, n):
    if name in ("T11", "T15"):
        return str(n)
    if name == "T18":
        return rf"$h=1/{n}$"
    return rf"${n}^2$"


def refinement():
    data = {name: [load(f"ts2_{name}_{n:05d}") for n in spec[1]] for name, spec in cases.TS2.items()}
    # extra grids of fine.py (compiled fluxes) enter the tables, not the snapshots
    extra = {name: [dict(load(p.stem), fine=True) for p in sorted(DATA.glob(f"ts2fine_{name}_*.pkl"))]
             for name in data}
    summary = []
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2))
    for ax, (name, base) in zip(axes.flat, data.items()):
        runs = base + extra[name]
        label = cases.TS2[name][3][0]
        rows, prev_diff = [], None
        for k, r in enumerate(runs):
            J = r["J"][-1]
            rel = diff = None
            if k:
                rel = abs(J - runs[k - 1]["J"][-1]) / abs(J)
                c = runs[k - 1]
                e = np.abs(restrict(r, c) - c["Q"][-1, 0])
                diff = float(np.sum(e * c["V"]) / np.sum(np.abs(c["Q"][-1, 0]) * c["V"]))
            rows.append([mesh_label(name, r["n"]), f"{r['V'].size}", f"{J:.6g}",
                         "--" if rel is None else sci(rel), "--" if diff is None else sci(diff),
                         f"{r['wall']:.1f}" + (r"$^\dagger$" if r.get("fine") else "")])
        table(f"refine_{name}", "lrrccr",
              rf"mesh & cells & $J$ = {label} & $|\Delta J|/|J|$ & rel.\ $L^1$ change & wall (s)", rows)
        last = abs(runs[-1]["J"][-1] - runs[-2]["J"][-1]) / abs(runs[-1]["J"][-1])
        summary.append([name, label, mesh_label(name, runs[-1]["n"]), f"{runs[-1]['J'][-1]:.6g}",
                        f"{100 * last:.2f}\\%", f"{100 * diff:.2f}\\%",
                        "yes" if last < 0.01 else "no"])
        ax.semilogx([r["V"].size for r in runs], [r["J"][-1] for r in runs], "o-", ms=3.5)
        ax.set(title=f"{name}: {label}", xlabel="cells")
    axes.flat[-1].axis("off")
    savefig(fig, "ts2_refinement")
    table("refine_summary", "llllrrc",
          r"\multicolumn{7}{c}{Riemann solver: Rusanov for T5, HLL for the others} \\" "\n" r"\midrule" "\n"
          r"test & output $J$ & finest mesh & $J(T)$ & $|\Delta J|/|J|$ & $L^1$ change & $<1\%$?", summary)
    return data


def lines_t11(runs):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    for r, c in zip(runs, colors(len(runs))):
        x = r["x"][0]
        H = r["Q"][-1, 0] / 9.812
        eta, v = H - r["h"], r["Q"][-1, 1] / r["Q"][-1, 0]
        axes[0].plot(x, eta, color=c, label=f"n = {r['n']}")
        axes[1].plot(x, v, color=c)
        axes[2].plot(x, eta, color=c)
    axes[0].set(ylabel=r"$\eta$", title="T11 free surface, t = 0.2")
    axes[1].set(ylabel="$v$", title="velocity")
    axes[2].set(ylabel=r"$\eta$", title="zoom near the bump wave", xlim=(1.3, 1.7))
    for ax in axes:
        ax.set_xlabel("$x$")
    axes[0].legend()
    savefig(fig, "T11_snapshot")


def lines_t15(runs):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6))
    for r, c in zip(runs, colors(len(runs))):
        for ax in axes:
            ax.plot(r["x"][0], r["Q"][-1, 0], color=c, label=f"n = {r['n']}", lw=0.9)
    axes[0].set(title=r"T15 Shu--Osher density, t = 1.8".replace("--", "-"), ylabel=r"$\rho$", xlim=(-5, 5))
    axes[1].set(xlim=(0, 2.6), ylim=(2.5, 5.0), xlabel="$x$", ylabel=r"$\rho$", title="entropy waves behind the shock")
    axes[0].legend()
    savefig(fig, "T15_snapshot")


def fields_2d(name, runs, field, label, ncols, size, cmap="viridis", contours=0):
    fine = runs[-1]
    vals = [field(fine, k) for k in range(1, len(fine["t"]))]
    lo, hi = min(v.min() for v in vals), max(v.max() for v in vals)
    nrows = int(np.ceil(len(vals) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False)
    for ax, v, t in zip(axes.flat, vals, fine["t"][1:]):
        im = image(ax, fine["x"], v, lo, hi, cmap, contours)
        ax.set_title(f"{name} {label}, t = {t:g}")
    fig.colorbar(im, ax=axes, shrink=0.8)
    savefig(fig, f"{name}_snapshot")


def levels_2d(name, runs, field, label, size, ncols=4, cmap="viridis", contours=0):
    vals = [field(r, len(r["t"]) - 1) for r in runs]
    lo, hi = vals[-1].min(), vals[-1].max()
    fig, axes = plt.subplots(int(np.ceil(len(runs) / ncols)), ncols, figsize=size, squeeze=False)
    for ax, r, v in zip(axes.flat, runs, vals):
        im = image(ax, r["x"], v, lo, hi, cmap, contours)
        ax.set_title(f"{mesh_label(name, r['n'])}, t = {r['t'][-1]:g}")
    fig.colorbar(im, ax=axes, shrink=0.8)
    savefig(fig, f"{name}_levels")


def diagonal_cuts(name, runs, field, label):
    """Final-time profile along the diagonal x1 = x2 for every level."""
    fig, ax = plt.subplots(figsize=(8, 3.0))
    for r, c in zip(runs, colors(len(runs))):
        xs, ys, a = to_grid(r["x"], field(r, len(r["t"]) - 1))
        ax.plot(xs, np.diag(a), color=c, label=mesh_label(name, r["n"]))
    ax.set(xlabel="$x_1 = x_2$", ylabel=label, title=f"{name}: diagonal cut at t = {runs[-1]['t'][-1]:g}")
    ax.legend()
    savefig(fig, f"{name}_cut")


def ts2_all():
    data = refinement()
    lines_t11(data["T11"])
    lines_t15(data["T15"])
    scalar = lambda r, k: r["Q"][k, 0]
    depth = lambda r, k: r["Q"][k, 0] / 9.8
    dens = scalar
    # T5: initial condition is cos(4 pi x2); only one time of interest
    fields_2d("T5", data["T5"], scalar, "$q$", 1, (5.2, 4.2), "RdBu_r")
    levels_2d("T5", data["T5"], scalar, "$q$", (11, 2.8), cmap="RdBu_r")
    fields_2d("T12", data["T12"], depth, "$H$", 4, (11, 2.9))
    levels_2d("T12", data["T12"], depth, "$H$", (11, 2.8))
    diagonal_cuts("T12", data["T12"], depth, "$H$")
    fields_2d("T17", data["T17"], dens, r"$\rho$", 4, (11, 2.9), contours=24)
    levels_2d("T17", data["T17"], dens, r"$\rho$", (11, 2.8), contours=24)
    diagonal_cuts("T17", data["T17"], dens, r"$\rho$")
    fields_2d("T18", data["T18"], dens, r"$\rho$", 1, (8, 5.4), contours=30)
    levels_2d("T18", data["T18"], dens, r"$\rho$", (11, 4.6), ncols=2, contours=30)
    fields_2d("T19", data["T19"], dens, r"$\rho$", 4, (11, 2.9))
    levels_2d("T19", data["T19"], dens, r"$\rho$", (11, 2.8))
    diagonal_cuts("T19", data["T19"], dens, r"$\rho$")


# ====================================================================
# T13
# ====================================================================
def nozzle(n, mu, local, stretched):
    return load(f"nozzle_n{n:04d}_mu{mu:.1f}_{'local' if local else 'global'}_"
                f"{'stretched' if stretched else 'uniform'}")


def prim(r):
    q = r["Q"] / r["A"]
    rho, v = q[0], q[1] / q[0]
    P = 0.4 * (q[2] - 0.5 * rho * v * v)
    return rho, v, P, v / np.sqrt(1.4 * P / rho)


def t13_all():
    # residual histories
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4), sharey=True)
    rows = []
    for row, stretched in enumerate((False, True)):
        for ax, mu in zip(axes[row], cases.MUS):
            g, l = nozzle(200, mu, False, stretched), nozzle(200, mu, True, stretched)
            for r, lab in ((g, "global $\\Delta t$"), (l, "local $\\Delta t_i$")):
                ax.semilogy(np.arange(r["res"].size), r["res"], label=lab)
            mesh = "stretched" if stretched else "uniform"
            ax.set(title=rf"T13 $\mu$ = {mu:g}, {mesh} mesh", xlabel="pseudo-time iteration")
            fmt = lambda r: f"{r['its']}" if r["converged"] else f"$>${r['its']}"
            first = lambda r, tol: int(np.argmax(r["res"] < tol)) if (r["res"] < tol).any() else None
            diff = np.abs(g["Q"] - l["Q"]).max() / np.abs(g["Q"]).max()
            rows.append([mesh, f"{mu:g}", f"{first(g, 1e-6)}", f"{first(l, 1e-6)}", fmt(g), fmt(l),
                         f"{g['its'] / l['its']:.2f}", sci(diff)])
        axes[row, 0].set_ylabel(r"$\|r\|/\|r_0\|$")
    axes[0, 0].legend()
    savefig(fig, "T13_residual")
    table("t13_iterations", "llrrrrrc",
          r"mesh & $\mu$ & global ($10^{-6}$) & local ($10^{-6}$) & global ($10^{-10}$) & "
          r"local ($10^{-10}$) & speed-up & $\max|Q_g-Q_l|/\max|Q|$", rows)

    # stretched mesh
    fig, ax = plt.subplots(figsize=(8, 2.2))
    r = nozzle(200, 1.0, True, True)
    ax.semilogy(r["x"], r["dx"], ".", ms=2.5, label="stretched")
    ax.axhline(10 / 200, color="k", lw=0.8, ls="--", label="uniform")
    ax.set(xlabel="$x$", ylabel=r"$\Delta x_i$", title="cell widths, 200-cell meshes")
    ax.legend()
    savefig(fig, "T13_mesh")

    # solutions against the exact solution
    xe = np.linspace(0, 10, 2001)
    fig, axes = plt.subplots(3, 3, figsize=(11, 7.4), sharex=True)
    err_rows, J_rows, info = [], [], []
    for col, mu in enumerate(cases.MUS):
        ex = nozzle_exact.solve(mu, xe)
        info.append([f"{mu:g}", f"{ex['x_shock']:.4f}", f"{ex['M_shock']:.4f}"])
        for i, (key, lab) in enumerate((("rho", r"$\rho$"), ("P", "$P$"), ("M", "Mach"))):
            axes[i, col].plot(xe, ex[key], "k-", label="exact")
            axes[i, col].set_ylabel(lab)
        errs, Js = [], []
        for n, c in zip(cases.NOZZLE_LEVELS, colors(len(cases.NOZZLE_LEVELS))):
            r = nozzle(n, mu, True, False)
            rho, v, P, M = prim(r)
            for i, f in enumerate((rho, P, M)):
                axes[i, col].plot(r["x"], f, color=c, label=f"n = {n}")
            exn = nozzle_exact.solve(mu, r["x"])
            errs.append([np.mean(np.abs(rho - exn["rho"])), np.mean(np.abs(P - exn["P"]))])
            J = float(np.sum(P * r["dx"]))
            rel = "--" if not Js else sci(abs(J - Js[-1]) / abs(J))
            Js.append(J)
            # reference integral, split at the shock
            xs = exn["x_shock"]
            Jex = 0.0
            for a, b in ((0.0, xs - 1e-9), (xs + 1e-9, 10.0)):
                z = np.linspace(a, b, 4001)
                Jex += np.trapezoid(nozzle_exact.solve(mu, z)["P"], z)
            J_rows.append([f"{mu:g}" if n == cases.NOZZLE_LEVELS[0] else "", str(n), str(r["its"]),
                           f"{J:.5f}", rel, f"{Jex:.5f}", sci(abs(J - Jex) / Jex), f"{P[-1]:.4f}"])
        for j, n in enumerate(cases.NOZZLE_LEVELS):
            o = ["--", "--"] if j == 0 else [f"{np.log2(errs[j - 1][k] / errs[j][k]):.2f}" for k in (0, 1)]
            err_rows.append([f"{mu:g}" if j == 0 else "", str(n), sci(errs[j][0]), o[0], sci(errs[j][1]), o[1]])
        if col < 2:
            err_rows.append(r"\midrule")
            J_rows.append(r"\midrule")
        axes[0, col].set_title(rf"T13 steady state, $\mu$ = {mu:g}")
        axes[2, col].set_xlabel("$x$")
    axes[0, 0].legend()
    savefig(fig, "T13_solution")
    table("t13_exact", "lcc", r"$\mu$ & shock position $x_s$ & upstream Mach $M_1$", info)
    table("t13_errors", "llcrcr",
          r"$\mu$ & $n$ & $\|e_\rho\|_1$ & order & $\|e_P\|_1$ & order", err_rows)
    table("t13_refine", "llrccccc",
          r"$\mu$ & $n$ & iterations & $J=\int P\,dx$ & $|\Delta J|/|J|$ & $J_{\rm exact}$ & "
          r"rel.\ error & $P$ in last cell", J_rows)


# ====================================================================
# T11 lake at rest
# ====================================================================
def lake_all():
    levels = (50, 100, 200, 400, 800, 1600, 3200)
    runs = [load(f"lake_{n:05d}") for n in levels]
    rows = []
    for j, r in enumerate(runs):
        cells = [str(r["n"]), sci(r["h"])]
        for k in ("vinf", "v1", "v2", "etainf"):
            cells += [sci(r[k]), "--" if j == 0 else f"{np.log2(runs[j - 1][k] / r[k]):.2f}"]
        rows.append(cells)
    table("lake", "rc" + "cr" * 4,
          r"$n$ & $h$ & $\|v\|_\infty$ & order & $\|v\|_1$ & order & $\|v\|_2$ & order & "
          r"$\|\eta-1\|_\infty$ & order", rows)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    for r, c in zip(runs[::2], colors(len(runs[::2]))):
        axes[0].plot(r["x"], r["v"], color=c, label=f"n = {r['n']}")
        axes[1].plot(r["x"], r["eta"] - 1.0, color=c)
    axes[0].set(title="T11, $\\epsilon$ = 0: spurious velocity, t = 0.2", xlabel="$x$", ylabel="$v$")
    axes[1].set(title="free-surface error", xlabel="$x$", ylabel=r"$\eta-1$")
    axes[0].legend()
    h = np.array([r["h"] for r in runs])
    for k, lab in (("vinf", r"$\|v\|_\infty$"), ("v1", r"$\|v\|_1$"), ("etainf", r"$\|\eta-1\|_\infty$")):
        axes[2].loglog(h, [r[k] for r in runs], "o-", ms=3.5, label=lab)
    axes[2].loglog(h, 0.4 * runs[-1]["v1"] * h / h[-1], "k--", lw=0.8, label="slope 1")
    axes[2].set(title="convergence", xlabel="$h$")
    axes[2].legend()
    savefig(fig, "T11_lake")


# ====================================================================
# Tests table and bug injection
# ====================================================================
TESTS = [
    ("test_flux_consistency", "$f^\\star(u,u,n)=f(u)n$ for every equation set, Rusanov and HLL, random states and normals",
     "wrong flux term, wrong wave speed used as a flux"),
    ("test_flux_conservation", "$f^\\star(u^+,u^-,n)=-f^\\star(u^-,u^+,-n)$",
     "left/right states swapped, sign of the dissipation tied to orientation"),
    ("test_jacobian_finite_difference", "$B(u,n)$ against central differences of $f(u)n$ (SWE, Euler, quasi-1D)",
     "wrong Jacobian entry"),
    ("test_eigendecomposition", "$VV^{-1}=I$ and $B=V\\Lambda V^{-1}$", "wrong eigenvector or eigenvalue ordering"),
    ("test_scalar_jacobians", "scalar $B=\\beta\\cdot n$ or $un$ against finite differences", "missing factor in a scalar flux"),
    ("test_bc_advection", "eq.~(6) for char, dbc, nbc", "wrong upwind side in char"),
    ("test_bc_burgers", "eq.~(6) for char, dbc, out", "wrong boundary wave speed"),
    ("test_bc_shallow_water", "eq.~(6) for in, out, wall", "wall removes the tangential velocity"),
    ("test_bc_euler", "eq.~(6) for all six gas-dynamics boundary functions, 1D and 2D", "wrong prescribed variable"),
    ("test_bc_quasi1d", "eq.~(6) for the nozzle subin and subout", "area factor applied twice or not at all"),
    ("test_time_integrator_order", "orders 1, 3, 4 of RK1, RK3, RK4 on $q'=-q^2$", "wrong Runge--Kutta coefficient"),
    ("test_discrete_conservation", "$\\sum_i |K_i|Q_i$ constant to round-off, periodic meshes, 20 steps",
     "two cells computing different fluxes on a shared face"),
    ("test_regression_T1", "T1, 50 cells: stored $L^1$ error to 2\\%", "any change of accuracy or dissipation"),
    ("test_regression_T8", "T8, 100 cells, $t^\\star/2$: stored $L^1$ error to 2\\%", "wrong shock speed or dissipation"),
    ("test_regression_T14", "T14, 100 cells: stored $L^1$ error to 2\\%", "error in the Euler flux or HLL speeds"),
    ("test_lake_at_rest_T11", "T11, $\\epsilon=0$, 200 cells: stored spurious velocity to 2\\%",
     "sign or scaling of the bathymetry source"),
]
BUGS = {
    "A": ("sign of the HLL dissipation term flipped",
          "s1 * s2 * (qr - ql)) / denom", "-s1 * s2 * (qr - ql)) / denom"),
    "B": ("factor $1/2$ dropped from the Rusanov dissipation",
          "- 0.5 * s * (qr - ql))", "- s * (qr - ql))"),
}


def run_tests(src=None):
    """{test name: passed} and the unittest summary lines."""
    env = dict(os.environ)
    if src:
        env["FV_SRC"] = str(src)
    p = subprocess.run([sys.executable, str(ROOT / "tests" / "Part2_tests" / "test_part2.py")],
                       capture_output=True, text=True, env=env, timeout=600)
    out = p.stderr + p.stdout
    failed = set(re.findall(r"^(?:FAIL|ERROR): (\w+)", out, re.M))
    ran = int(re.search(r"^Ran (\d+) tests", out, re.M).group(1))
    assert ran == len(TESTS), f"expected {len(TESTS)} tests, ran {ran}\n{out}"
    return {t[0]: t[0] not in failed for t in TESTS}, out


def tests_all():
    passed, out = run_tests()
    (HERE / "data" / "tests_clean.log").write_text(out)
    esc = lambda s: s.replace("_", r"\_")
    table("tests", r"p{0.27\linewidth}p{0.31\linewidth}p{0.26\linewidth}c", "test & what it checks & bug it would catch & result",
          [[rf"\footnotesize\ttfamily {esc(n)[len('test' + chr(92) + '_'):]}", w, b,
            "pass" if passed[n] else r"\textbf{FAIL}"] for n, w, b in TESTS])
    rows = []
    for key, (desc, old, new) in BUGS.items():
        with tempfile.TemporaryDirectory() as tmp:
            for f in (ROOT / "src").glob("*.py"):
                shutil.copy(f, tmp)
            target = Path(tmp) / "RiemannSolvers.py"
            text = target.read_text()
            assert text.count(old) == 1, f"bug {key}: pattern not found exactly once"
            target.write_text(text.replace(old, new))
            res, out = run_tests(tmp)
        (HERE / "data" / f"tests_bug{key}.log").write_text(out)
        bad = [esc(n) for n, ok in res.items() if not ok]
        rows.append([key, desc, r"\footnotesize\ttfamily " + r"\newline ".join(bad), f"{len(bad)}/{len(TESTS)}"])
        rows.append([key + " reverted", "original source", "none",
                     f"{sum(not v for v in passed.values())}/{len(TESTS)}"])
    table("bugs", r"lp{0.3\linewidth}p{0.36\linewidth}c", "bug & injected change & failing tests & failed", rows)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    steps = {"ts1": ts1_all, "ts2": ts2_all, "t13": t13_all, "lake": lake_all, "tests": tests_all}
    for name in sys.argv[1:] or steps:
        steps[name]()
        print("built", name, flush=True)
