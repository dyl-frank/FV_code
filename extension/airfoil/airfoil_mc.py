"""Monte Carlo UQ of steady transonic NACA 0012 flow (T20) under uncertain Mach, gamma and thickness.

Draws independent samples of the inputs (airfoil_inputs.py), runs the steady model for each
(airfoil_model.py), and estimates the statistics of the QoIs: mean and standard deviation with
their standard errors, 5/50/95 % percentiles, histograms, the mean +- std band of the surface Cp,
and the convergence of the estimators with the number of samples (error ~ N^-1/2).

    python airfoil_mc.py -n 100 [--nref 0] [--workers 8]   # run 100 MORE samples (appended)
    python airfoil_mc.py --analyze-only                    # statistics and figures only

Results: MC-RESULTS.NREF.<n>/mc_samples.npz ; figures and summary.csv in the same folder.
Sample i always uses the random stream (seed, i), so a study can be extended at any time.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import airfoil_inputs as inp
import airfoil_model as model
import airfoil_runs as runs

LABELS = {"cd": "$c_d$", "cp_min": r"$C_{p,\min}$", "x_shock": r"$x_{\rm shock}$", "mach_max": r"$M_{\max}$"}


def run(args):
    out = runs.results_dir("MC", args.nref)
    path = out / "mc_samples.npz"
    settings = runs.settings_from_args(args)
    settings["seed"] = args.seed
    start = len(runs.load(path)["ok"]) if path.exists() else 0
    X = np.array([inp.mc_sample(i, args.seed) for i in range(start, start + args.n)])
    print(f"Monte Carlo: samples {start}..{start + args.n - 1}, nref {args.nref}, {args.workers} workers")
    results = runs.evaluate(X, settings, workers=args.workers, label="MC")
    data = runs.save(path, runs.to_arrays(X, results, len(runs.x_surface(args.nref))), settings)
    print(f"{path}: {len(data['ok'])} samples ({int(data['ok'].sum())} ok, "
          f"{int(data['converged'].sum())} converged)")


def usable(data):
    """Samples to use: the run succeeded and reached the residual tolerance."""
    return data["ok"] & data["converged"]


def analyze(args):
    out = runs.results_dir("MC", args.nref)
    data = runs.load(out / "mc_samples.npz")
    keep = usable(data)
    n = int(keep.sum())
    print(f"{len(keep)} samples, {n} used ({int((~data['ok']).sum())} failed, "
          f"{int((data['ok'] & ~data['converged']).sum())} not converged)")
    if n < 2:
        raise SystemExit("need at least 2 usable samples")

    rows = []
    for q in model.SCALAR_QOIS:
        y = data[q][keep]
        mean, sd = y.mean(), y.std(ddof=1)
        rows.append(dict(qoi=q, n=n, mean=mean, se_mean=sd / np.sqrt(n), std=sd,
                         se_std=sd / np.sqrt(2 * (n - 1)),           # normal approximation
                         p05=np.percentile(y, 5), p50=np.percentile(y, 50), p95=np.percentile(y, 95)))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'QoI':10} {'mean':>10} {'+-SE':>9} {'std':>10} {'5%':>9} {'50%':>9} {'95%':>9}")
    for r in rows:
        print(f"{r['qoi']:10} {r['mean']:10.5f} {r['se_mean']:9.5f} {r['std']:10.5f} "
              f"{r['p05']:9.5f} {r['p50']:9.5f} {r['p95']:9.5f}")

    # histograms
    fig, axes = plt.subplots(1, len(model.SCALAR_QOIS), figsize=(4 * len(model.SCALAR_QOIS), 3.4))
    for ax, q in zip(axes, model.SCALAR_QOIS):
        ax.hist(data[q][keep], bins=max(8, int(np.sqrt(n))), density=True, color="C0", alpha=0.8)
        ax.set(xlabel=LABELS[q], ylabel="density")
    fig.suptitle(f"Monte Carlo, N = {n} (nref {args.nref})")
    fig.tight_layout()
    fig.savefig(out / "histograms.pdf")
    plt.close(fig)

    # inputs vs outputs (scatter): which input drives which QoI
    fig, axes = plt.subplots(len(model.SCALAR_QOIS), inp.D, figsize=(3.2 * inp.D, 2.6 * len(model.SCALAR_QOIS)),
                             squeeze=False)
    for i, q in enumerate(model.SCALAR_QOIS):
        for j, name in enumerate(inp.NAMES):
            axes[i, j].plot(data["X"][keep, j], data[q][keep], ".", ms=3)
            axes[i, j].set(xlabel=name if i == len(model.SCALAR_QOIS) - 1 else "",
                           ylabel=LABELS[q] if j == 0 else "")
    fig.tight_layout()
    fig.savefig(out / "scatter.pdf")
    plt.close(fig)

    # surface Cp: mean +- std and 5-95 % band
    x, cp = data["x_surf"], data["cp_surf"][keep]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(x, *np.percentile(cp, [5, 95], axis=0), color="C0", alpha=0.2, label="5-95 %")
    ax.fill_between(x, cp.mean(0) - cp.std(0), cp.mean(0) + cp.std(0), color="C0", alpha=0.4, label="mean $\\pm$ std")
    ax.plot(x, cp.mean(0), "C0-", label="mean")
    ax.invert_yaxis()
    ax.set(xlabel="$x_1$", ylabel="$C_p$", title=f"surface $C_p$, Monte Carlo N = {n}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "cp_band.pdf")
    plt.close(fig)

    # convergence of the estimators: running mean with a 95 % interval, and the SE ~ N^-1/2
    order = np.arange(n)
    fig, axes = plt.subplots(2, len(model.SCALAR_QOIS), figsize=(4 * len(model.SCALAR_QOIS), 6), squeeze=False)
    N = order + 1
    for j, q in enumerate(model.SCALAR_QOIS):
        y = data[q][keep]
        run_mean = np.cumsum(y) / N
        run_sd = np.array([y[:k].std(ddof=1) if k > 1 else np.nan for k in N])
        se = run_sd / np.sqrt(N)
        axes[0, j].plot(N, run_mean, "C0-")
        axes[0, j].fill_between(N, run_mean - 1.96 * se, run_mean + 1.96 * se, color="C0", alpha=0.25)
        axes[0, j].set(xlabel="N", ylabel=f"mean {LABELS[q]}")
        axes[1, j].loglog(N[1:], se[1:], "C0-", label="SE of the mean")
        axes[1, j].loglog(N[1:], se[-1] * np.sqrt(N[-1] / N[1:]), "k--", lw=1, label="$N^{-1/2}$")
        axes[1, j].set(xlabel="N", ylabel="standard error")
        axes[1, j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "convergence.pdf")
    plt.close(fig)
    print(f"\nwrote summary.csv, histograms.pdf, scatter.pdf, cp_band.pdf, convergence.pdf to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=50, help="number of NEW samples to run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--analyze-only", action="store_true")
    runs.add_model_args(ap)
    args = ap.parse_args()
    if not args.analyze_only:
        run(args)
    analyze(args)


if __name__ == "__main__":
    main()
