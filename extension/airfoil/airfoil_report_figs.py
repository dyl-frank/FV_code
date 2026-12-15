"""Report figures of the airfoil UQ study, from stored MC and PCE results (no new solves).

    python airfoil_report_figs.py [--nref 3] [--out DIR]

  input_output.pdf  x_shock and C_p,min against each input: MC samples (dots) and the PCE main
                    effect E[y | x_j] (line, other inputs averaged out), with the Sobol index S_j.
  cp_by_mach.pdf    surface C_p of every MC sample, coloured by its free-stream Mach number.
  validation.pdf    PCE prediction against the model on the MC samples (2 x 2).

Default OUT is the report folder figures/extension_airfoil when it exists, else PCE-RESULTS.NREF.<n>.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import airfoil_inputs as inp
import airfoil_model as model
import airfoil_runs as runs
from airfoil_mc import LABELS, usable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pce"))
from pce_basis import fit_best_degree, poly_1d        # noqa: E402

REPORT_FIGS = Path(__file__).resolve().parents[3] / "figures" / "extension_airfoil"
INPUT_LABELS = {"mach": r"$M_\infty$", "gamma": r"$\gamma$", "thickness": "thickness $t$"}
SHOWN = ("x_shock", "cp_min")       # the two QoIs that are mesh-converged on nref 3
BLUE, ORANGE = "#257de0", "#f47230"


def main_effect(pce, k, j, xi):
    """E[y_k | xi_j] at germ values xi: the constant plus every term that depends on input j only."""
    a = pce.alpha
    only_j = np.all(np.delete(a, j, axis=1) == 0, axis=1)
    V = poly_1d(inp.KINDS[j], xi, pce.p)
    return V[:, a[only_j, j]] @ pce.coef[only_j, k]


def from_germ(j, xi):
    _, kind, (a, b) = inp.INPUTS[j]
    return (a + b) / 2 + xi * (b - a) / 2 if kind == "uniform" else a + b * xi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nref", type=int, default=3)
    ap.add_argument("--max-degree", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out) if args.out else (REPORT_FIGS if REPORT_FIGS.parent.exists()
                                           else runs.results_dir("PCE", args.nref))
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "savefig.dpi": 300})

    mc = runs.load(runs.results_dir("MC", args.nref) / "mc_samples.npz")
    pc = runs.load(runs.results_dir("PCE", args.nref) / "pce_design.npz")
    km, kp = usable(mc), usable(pc)
    Y = np.column_stack([pc[q][kp] for q in model.SCALAR_QOIS])
    fits, best, _ = fit_best_degree(inp.KINDS, inp.to_germ(pc["X"][kp]), Y,
                                    list(range(1, args.max_degree + 1)))

    # ---- inputs vs outputs with PCE main effects
    fig, axes = plt.subplots(len(SHOWN), inp.D, figsize=(6.5, 3.6), layout="constrained", sharey="row")
    for i, q in enumerate(SHOWN):
        k = model.SCALAR_QOIS.index(q)
        pce = fits[best[k]]
        S1 = pce.sobol_first()[:, k]
        for j, name in enumerate(inp.NAMES):
            ax = axes[i, j]
            x = mc["X"][km, j]
            ax.plot(x, mc[q][km], "o", ms=2.5, color=BLUE, alpha=0.55, mec="none",
                    label="MC samples" if (i, j) == (0, 0) else None)
            # uniform: whole range; normal: the range the samples cover (no extrapolation into the tails)
            mu, sd = inp.INPUTS[j][2]
            lo, hi = (-1.0, 1.0) if inp.KINDS[j] == "uniform" else ((x.min() - mu) / sd, (x.max() - mu) / sd)
            xi = np.linspace(lo, hi, 200)
            me = main_effect(pce, k, j, xi)
            ax.plot(from_germ(j, xi), me, color=ORANGE, lw=1.8,
                    label="PCE main effect" if (i, j) == (0, 0) else None)
            ax.text(0.04, 0.92, f"$S_j = {S1[j]:.2f}$", transform=ax.transAxes, va="top",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
            if i == len(SHOWN) - 1:
                ax.set_xlabel(INPUT_LABELS[name])
            if j == 0:
                ax.set_ylabel(LABELS[q])
            ax.grid(alpha=0.3)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            slope = (me[-1] - me[0]) / (from_germ(j, xi[-1]) - from_germ(j, xi[0]))
            print(f"{q:8} vs {name:9}: main effect {me.min():.4f} .. {me.max():.4f}, "
                  f"mean slope {slope:.3f}, S1 {S1[j]:.3f}")
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(out / "input_output.pdf")
    plt.close(fig)

    # ---- surface Cp coloured by Mach
    fig, ax = plt.subplots(figsize=(4.6, 2.9), layout="constrained")
    m = mc["X"][km, 0]
    norm = plt.Normalize(*inp.INPUTS[0][2])
    cmap = plt.get_cmap("viridis")
    for idx in np.argsort(m):
        ax.plot(mc["x_surf"], mc["cp_surf"][km][idx], color=cmap(norm(m[idx])), lw=0.7, alpha=0.8)
    ax.invert_yaxis()
    ax.set(xlabel="$x/c$", ylabel="$C_p$")
    ax.grid(alpha=0.3)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=r"$M_\infty$")
    fig.savefig(out / "cp_by_mach.pdf")
    plt.close(fig)

    # ---- validation, 2 x 2
    fig, axes = plt.subplots(2, 2, figsize=(5.2, 4.4), layout="constrained")
    Xi_mc = inp.to_germ(mc["X"][km])
    for ax, q in zip(axes.flat, model.SCALAR_QOIS):
        k = model.SCALAR_QOIS.index(q)
        y, yh = mc[q][km], fits[best[k]](Xi_mc)[:, k]
        r2 = 1 - np.mean((y - yh) ** 2) / np.var(y)
        ax.plot(y, yh, "o", ms=2.5, color=BLUE, alpha=0.6, mec="none")
        lim = [min(y.min(), yh.min()), max(y.max(), yh.max())]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set(xlabel=f"model {LABELS[q]}", ylabel=f"PCE {LABELS[q]}",
               title=f"$R^2 = {r2:.3f}$ ($p = {best[k]}$)")
        ax.grid(alpha=0.3)
    fig.savefig(out / "validation.pdf")
    plt.close(fig)
    print("wrote", ", ".join(str(out / f) for f in ("input_output.pdf", "cp_by_mach.pdf", "validation.pdf")))


if __name__ == "__main__":
    main()
