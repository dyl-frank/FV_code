"""Non-intrusive polynomial chaos expansion (PCE) of steady transonic NACA 0012 flow (T20).

The PCE counterpart of airfoil_mc.py, with the same model, inputs and QoIs. The model is run at
the points of a Latin hypercube design; a total-degree PCE in orthonormal Legendre (uniform inputs)
/ Hermite (normal inputs) polynomials is fitted by least squares (../pce/pce_basis.py, the same
code as the tsunami PCE), the degree chosen per QoI by leave-one-out (LOO) error. Mean and variance
come from the coefficients, Sobol indices from sums of squared coefficients, percentiles from
sampling the cheap surrogate.

    python airfoil_pce.py -n 70 [--nref 0] [--workers 8]   # run 70 MORE design points (appended)
    python airfoil_pce.py --analyze-only [--max-degree 4]  # fit, statistics, figures

With Monte Carlo results of the same nref (airfoil_mc.py), they are the independent test set:
R^2 of the surrogate on them, PCE vs MC mean / std / Cp band, and the convergence of the PCE
statistics with the number of design points next to the Monte Carlo standard error.

Results: PCE-RESULTS.NREF.<n>/pce_design.npz ; figures and summary.csv in the same folder.
The shock makes x_shock and the surface Cp near the shock non-smooth functions of the inputs:
expect slower PCE convergence (larger LOO error) there than for c_d or the suction peak.
"""
import argparse
import csv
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
from pce_basis import PCE, fit_best_degree, n_terms        # noqa: E402

N_SURROGATE = 200_000


def run(args):
    out = runs.results_dir("PCE", args.nref)
    path = out / "pce_design.npz"
    settings = runs.settings_from_args(args)
    settings.update(rule=args.rule, seed=args.seed)
    start = len(runs.load(path)["ok"]) if path.exists() else 0
    # the design is regenerated for the new total size; points already run are kept as they are
    # (an LHS of size n is not a superset of a smaller one, so an extended design is a union of LHS)
    X = inp.design(args.n, rule=args.rule, seed=args.seed + start)
    print(f"PCE design: points {start}..{start + args.n - 1} ({args.rule}), nref {args.nref}, "
          f"{args.workers} workers")
    results = runs.evaluate(X, settings, workers=args.workers, label="PCE")
    data = runs.save(path, runs.to_arrays(X, results, len(runs.x_surface(args.nref))), settings)
    print(f"{path}: {len(data['ok'])} points ({int(usable(data).sum())} usable)")


def germ_samples(n, seed=1):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(-1, 1, n) if k == "uniform" else rng.standard_normal(n)
                            for k in inp.KINDS])


def r2(y, yhat):
    return 1.0 - np.mean((y - yhat) ** 2) / np.var(y)


def analyze(args):
    out = runs.results_dir("PCE", args.nref)
    data = runs.load(out / "pce_design.npz")
    keep = usable(data)
    Xi = inp.to_germ(data["X"][keep])
    n = len(Xi)
    degrees = list(range(1, args.max_degree + 1))
    print(f"{len(keep)} design points, {n} used; terms per degree: "
          + ", ".join(f"p={p}: {n_terms(inp.D, p)}" for p in degrees))

    mc_path = runs.results_dir("MC", args.nref) / "mc_samples.npz"
    mc = runs.load(mc_path) if mc_path.exists() else None
    if mc is not None:
        mc_keep = usable(mc)
        Xi_mc = inp.to_germ(mc["X"][mc_keep])
        print(f"Monte Carlo test set: {int(mc_keep.sum())} samples from {mc_path.parent.name}")

    # ---- scalar QoIs: degree by LOO, moments, Sobol indices, percentiles from the surrogate
    Y = np.column_stack([data[q][keep] for q in model.SCALAR_QOIS])
    fits, best, loo = fit_best_degree(inp.KINDS, Xi, Y, degrees)
    Z = germ_samples(N_SURROGATE)
    rows, sobol_rows = [], []
    for k, q in enumerate(model.SCALAR_QOIS):
        pce = fits[best[k]]
        mean, var = pce.coef[0, k], np.sum(pce.coef[1:, k] ** 2)
        ysur = pce(Z)[:, k]
        row = dict(qoi=q, degree=int(best[k]), loo=float(loo[k]), mean=mean, std=np.sqrt(var),
                   p05=np.percentile(ysur, 5), p50=np.percentile(ysur, 50), p95=np.percentile(ysur, 95))
        S1, ST = pce.sobol_first()[:, k], pce.sobol_total()[:, k]
        for j, name in enumerate(inp.NAMES):
            sobol_rows.append(dict(qoi=q, input=name, S1=S1[j], ST=ST[j]))
        if mc is not None:
            y_mc = mc[q][mc_keep]
            row.update(r2_mc=r2(y_mc, pce(Xi_mc)[:, k]), mc_mean=y_mc.mean(), mc_std=y_mc.std(ddof=1),
                       mc_se_mean=y_mc.std(ddof=1) / np.sqrt(len(y_mc)))
        rows.append(row)

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "sobol.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sobol_rows[0]))
        w.writeheader()
        w.writerows(sobol_rows)

    print(f"\n{'QoI':10} {'p':>2} {'LOO':>8} {'mean':>10} {'std':>10} {'5%':>9} {'95%':>9}"
          + ("   | MC mean +- SE         MC std    R2(MC)" if mc is not None else ""))
    for r in rows:
        line = (f"{r['qoi']:10} {r['degree']:2d} {r['loo']:8.1e} {r['mean']:10.5f} {r['std']:10.5f} "
                f"{r['p05']:9.5f} {r['p95']:9.5f}")
        if mc is not None:
            line += f"   | {r['mc_mean']:9.5f} +- {r['mc_se_mean']:.5f}  {r['mc_std']:9.5f}  {r['r2_mc']:7.3f}"
        print(line)
    print("\nSobol indices (S1 / ST):")
    for q in model.SCALAR_QOIS:
        print(f"  {q:10} " + "  ".join(f"{r['input']}: {r['S1']:.3f} / {r['ST']:.3f}"
                                       for r in sobol_rows if r["qoi"] == q))

    # ---- Sobol bar charts
    fig, axes = plt.subplots(1, len(model.SCALAR_QOIS), figsize=(4 * len(model.SCALAR_QOIS), 3.4), sharey=True)
    pos = np.arange(inp.D)
    for ax, q in zip(axes, model.SCALAR_QOIS):
        S1 = [r["S1"] for r in sobol_rows if r["qoi"] == q]
        ST = [r["ST"] for r in sobol_rows if r["qoi"] == q]
        ax.bar(pos - 0.2, S1, 0.4, label="$S_1$")
        ax.bar(pos + 0.2, ST, 0.4, label="$S_T$")
        ax.set_xticks(pos, inp.NAMES)
        ax.set(title=LABELS[q], ylim=(0, 1.05))
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sobol.pdf")
    plt.close(fig)

    # ---- surface Cp: one PCE per surface cell, degree with the lowest mean LOO
    cp = data["cp_surf"][keep]
    cp_fits, _, _ = fit_best_degree(inp.KINDS, Xi, cp, degrees)
    p_cp = min(cp_fits, key=lambda p: np.nanmean(cp_fits[p].loo))
    cpp = cp_fits[p_cp]
    cp_mean, cp_std = cpp.mean(), np.sqrt(cpp.variance())
    x = data["x_surf"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(x, cp_mean - cp_std, cp_mean + cp_std, color="C1", alpha=0.35, label=f"PCE mean $\\pm$ std (p={p_cp})")
    ax.plot(x, cp_mean, "C1-")
    if mc is not None:
        cpm = mc["cp_surf"][mc_keep]
        ax.plot(x, cpm.mean(0), "k--", lw=1, label=f"MC mean (N={len(cpm)})")
        ax.plot(x, cpm.mean(0) - cpm.std(0), "k:", lw=1, label="MC mean $\\pm$ std")
        ax.plot(x, cpm.mean(0) + cpm.std(0), "k:", lw=1)
    ax.invert_yaxis()
    ax.set(xlabel="$x_1$", ylabel="$C_p$", title=f"surface $C_p$, PCE from {n} runs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "cp_band.pdf")
    plt.close(fig)

    if mc is not None:
        validation_plots(out, fits, best, Xi_mc, mc, mc_keep)
        convergence_study(out, Xi, Y, mc, mc_keep, degrees, args.seed)
    print(f"\nwrote summary.csv, sobol.csv, sobol.pdf, cp_band.pdf"
          + (", validation.pdf, convergence.pdf, convergence.csv" if mc is not None else "") + f" to {out}")


def validation_plots(out, fits, best, Xi_mc, mc, mc_keep):
    """Surrogate prediction vs model output on the Monte Carlo samples (an independent test set)."""
    fig, axes = plt.subplots(1, len(model.SCALAR_QOIS), figsize=(4 * len(model.SCALAR_QOIS), 3.6))
    for k, (ax, q) in enumerate(zip(axes, model.SCALAR_QOIS)):
        y, yhat = mc[q][mc_keep], fits[best[k]](Xi_mc)[:, k]
        lo, hi = min(y.min(), yhat.min()), max(y.max(), yhat.max())
        ax.plot(y, yhat, ".", ms=4)
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set(xlabel=f"model {LABELS[q]}", ylabel="PCE", title=f"$R^2$ = {r2(y, yhat):.3f} (p = {best[k]})")
    fig.tight_layout()
    fig.savefig(out / "validation.pdf")
    plt.close(fig)


def convergence_study(out, Xi, Y, mc, mc_keep, degrees, seed, repeats=10):
    """Error of the PCE mean / std against the Monte Carlo estimate, vs number of design points,
    per degree (random subsets of the design, averaged over repeats). The MC estimate is itself
    uncertain: errors below its standard error (dotted line) are not resolved."""
    rng = np.random.default_rng(seed)
    n = len(Xi)
    ref_mean = np.array([mc[q][mc_keep].mean() for q in model.SCALAR_QOIS])
    ref_std = np.array([mc[q][mc_keep].std(ddof=1) for q in model.SCALAR_QOIS])
    se_mean = ref_std / np.sqrt(mc_keep.sum())
    rows = []
    for p in degrees:
        P = n_terms(inp.D, p)
        m_min = max(P + 2, int(1.5 * P))
        if m_min > n:
            continue                                   # too few design points for this degree
        sizes = np.unique(np.geomspace(m_min, n, 6).astype(int))
        for m in sizes:
            em, es = [], []
            for _ in range(repeats if m < n else 1):
                idx = rng.choice(n, m, replace=False)
                pce = PCE(inp.KINDS, p).fit(Xi[idx], Y[idx])
                em.append(np.abs(pce.coef[0] - ref_mean))
                es.append(np.abs(np.sqrt(np.sum(pce.coef[1:] ** 2, 0)) - ref_std))
            rows.append((p, int(m), np.mean(em, 0), np.mean(es, 0)))
    with open(out / "convergence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["degree", "n"] + [f"err_mean_{q}" for q in model.SCALAR_QOIS]
                   + [f"err_std_{q}" for q in model.SCALAR_QOIS])
        for p, m, em, es in rows:
            w.writerow([p, m, *em, *es])

    fig, axes = plt.subplots(2, len(model.SCALAR_QOIS), figsize=(4 * len(model.SCALAR_QOIS), 6.5), squeeze=False)
    for k, q in enumerate(model.SCALAR_QOIS):
        for p in degrees:
            pts = [(m, em[k], es[k]) for pp, m, em, es in rows if pp == p]
            if pts:
                m, em, es = map(np.array, zip(*pts))
                axes[0, k].loglog(m, em, "o-", ms=3, label=f"PCE p={p}")
                axes[1, k].loglog(m, es, "o-", ms=3, label=f"PCE p={p}")
        N = np.arange(2, max(n, 2) * 4)
        axes[0, k].loglog(N, ref_std[k] / np.sqrt(N), "k--", lw=1, label="MC SE, N runs")
        axes[0, k].axhline(se_mean[k], color="k", ls=":", lw=1, label="SE of MC reference")
        axes[0, k].set(xlabel="model runs", ylabel=f"|error| mean {LABELS[q]}")
        axes[1, k].set(xlabel="model runs", ylabel=f"|error| std {LABELS[q]}")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "convergence.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=2 * n_terms(inp.D, 4),
                    help="number of NEW design points (default 2 x terms of degree 4)")
    ap.add_argument("--rule", choices=("lhs", "sobol", "random"), default="lhs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-degree", type=int, default=4)
    ap.add_argument("--analyze-only", action="store_true")
    runs.add_model_args(ap)
    args = ap.parse_args()
    if not args.analyze_only:
        run(args)
    analyze(args)


if __name__ == "__main__":
    main()
