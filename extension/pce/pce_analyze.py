"""Fit the polynomial chaos expansion (PCE) to the design runs and analyse it: the PCE counterpart of
mc_analyze.py and mc_convergence.py.

Per gauge and quantity of interest (QoI: eta_max, eta_min, amp, t_arrival, t_peak, rms, as in the
Monte Carlo analysis) and for every time of the gauge series eta_ts:
  * PCE of total degree p = 1..--pmax in the nine standardised prior inputs (pce_basis.py), fitted
    by least squares; per output the degree with the lowest leave-one-out (LOO) error is kept,
    among degrees with at least --min-ratio x (number of terms) runs (2, as in PCE_Sensitivity_Analy);
  * mean and standard deviation from the coefficients; percentiles and exceedance probabilities by
    sampling the PCE (--n-surrogate draws from the prior);
  * Sobol indices from the coefficients: first order S1, total ST, second order for the main pairs;
  * validation against the Monte Carlo runs (an independent random test set from the same prior):
    R2 of the PCE predictions, and PCE vs MC mean, standard deviation and exceedance probabilities;
  * convergence study (as in PCE_Sensitivity_Analy): test error vs number of training runs for each
    degree, on random subsets of the design.

Outputs (figures/, one file per QoI where it applies):
    summary.csv        per gauge and QoI: degree, LOO error, test R2, PCE and MC mean / std /
                       percentiles, P(eta_max > threshold)
    sobol_S1.csv, sobol_ST.csv, sobol_S2.csv
    sobol/<qoi>_ST.png, <qoi>_S1.png         heat maps gauges x inputs
    validation/<qoi>.png                     PCE prediction vs simulation on the MC runs
    compare/<qoi>.png                        PCE vs MC mean and std per gauge
    timeseries/<gauge>.png                   mean +- 2 std of eta(t): PCE vs MC
    convergence/<qoi>.png, convergence.csv   test error vs training-set size, per degree

    python pce_analyze.py [--order 1] [--res 3] [--pmax 5]
        (reads PCE-RESULTS.ORDER.<order>.RES.<res>, validates against MC-RESULTS.ORDER.<order>.RES.<res>,
         writes figures/PCE-RESULTS.ORDER.<order>.RES.<res>/; --results, --mc, --out override)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "monte_carlo"))
sys.path.insert(0, str(HERE))
import mc_common as C                                         # noqa: E402
import pce_basis as B                                         # noqa: E402
import pce_inputs as I                                        # noqa: E402
from pce_tsunami import FILENAME                             # noqa: E402

SCALAR_QOIS = ["eta_max", "eta_min", "amp", "t_arrival", "t_peak", "rms"]
PCTS = (2.5, 50.0, 97.5)


def load(path, all_gauges, max_records=None):
    A = C.load_all(path, all_gauges=all_gauges, no_deterministic=False, verbose=False, max_records=max_records)
    X = I.inputs_of(A.s)
    return A, X


def outputs(A, names):
    """Scalar QoI matrix (n, nq * ng) with column labels, for the gauges `names` (in that order)."""
    idx = [A.names.index(g) for g in names]
    cols, labels = [], []
    for q in SCALAR_QOIS:
        cols.append(A.R[q][:, idx])
        labels += [(q, g) for g in names]
    return np.concatenate(cols, 1), labels


def prior_germ(n, seed):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(-1, 1, n) if k == "uniform" else rng.standard_normal(n) for k in I.KINDS])


def predict_best(fits, best, Z):
    """Prediction of each output with its own best degree: (n, m)."""
    out = np.full((len(Z), len(best)), np.nan)
    for p, m in fits.items():
        cols = np.where(best == p)[0]
        if len(cols):
            out[:, cols] = m(Z)[:, cols]
    return out


def gather(fits, best, attr):
    """Per-output value of a PCE property (mean, variance, sobol_first, ...) taken from its best degree."""
    vals = {p: getattr(m, attr)() for p, m in fits.items()}
    first = next(iter(vals.values()))
    out = np.full_like(first, np.nan)
    for p, v in vals.items():
        cols = best == p
        out[..., cols] = v[..., cols]
    return out


def r2(y, yhat):
    ok = np.isfinite(y) & np.isfinite(yhat)
    if ok.sum() < 3 or np.var(y[ok]) == 0:
        return np.nan
    return 1 - np.mean((y[ok] - yhat[ok]) ** 2) / np.var(y[ok])


def convergence(Z, Y, Zt, Yt, labels, degrees, min_ratio, reps, seed):
    """Relative RMSE on the test set vs training size, per degree and QoI (median over gauges)."""
    rng = np.random.default_rng(seed)
    n_all, rows = len(Z), []
    for p in degrees:
        P = B.n_terms(I.D, p)
        n_min = int(np.ceil(min_ratio * P))
        if n_min > n_all:
            continue
        Ns = np.unique(np.geomspace(n_min, n_all, 8).astype(int))
        for N in Ns:
            errs = []
            for _ in range(reps if N < n_all else 1):
                sub = rng.choice(n_all, N, replace=False)
                m = B.PCE(I.KINDS, p).fit(Z[sub], Y[sub])
                e = (m(Zt) - Yt) / np.nanstd(Yt, 0)
                errs.append(np.sqrt(np.nanmean(e ** 2, 0)))
            err = np.nanmean(errs, 0)
            for q in SCALAR_QOIS:
                cols = [k for k, (qq, _) in enumerate(labels) if qq == q]
                rows.append((q, p, P, int(N), float(np.nanmedian(err[cols]))))
        print(f"  convergence: degree {p} done ({len(Ns)} sizes)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", type=int, choices=[1, 2], default=1, help="spatial order of the runs")
    ap.add_argument("--res", type=int, default=3, help="grid resolution (arc-minutes) of the runs")
    ap.add_argument("--results", default=None, help=f"PCE results folder (or the file {FILENAME}); "
                    "default PCE-RESULTS.ORDER.<order>.RES.<res>")
    ap.add_argument("--mc", default=None, help="Monte Carlo results for validation ('' to skip); "
                    "default MC-RESULTS.ORDER.<order>.RES.<res> (same order and resolution)")
    ap.add_argument("--mc-max", type=int, default=20000, help="at most this many MC runs as the test set")
    ap.add_argument("--out", default=None, help="default: figures/<results folder name>")
    ap.add_argument("--pmax", type=int, default=5)
    ap.add_argument("--min-ratio", type=float, default=2.0, help="runs per PCE term needed for a degree")
    ap.add_argument("--n-surrogate", type=int, default=200000, help="prior draws of the PCE for percentiles")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 1.0, 2.0, 3.0])
    ap.add_argument("--all-gauges", action="store_true")
    ap.add_argument("--no-convergence", action="store_true")
    ap.add_argument("--reps", type=int, default=3, help="random subsets per size in the convergence study")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import matplotlib.pyplot as plt

    res = Path(args.results or C.paths.pce_results(args.order, args.res))
    pce_file = res if res.is_file() else res / FILENAME
    out = Path(args.out or C.paths.figures_for(res))
    if args.mc is None:
        args.mc = str(C.paths.mc_results(args.order, args.res))
    A, X = load(pce_file, args.all_gauges)
    Z = I.to_germ(X)
    names = list(A.names)
    have_mc = bool(args.mc) and (Path(args.mc) / "mc_samples.bin").exists()
    if have_mc:
        M, Xm = load(Path(args.mc), args.all_gauges, args.mc_max)
        names = [g for g in names if g in M.names]
        Zm = I.to_germ(Xm)
    print(f"PCE design: {len(Z)} runs ({A.cfg.get('n_failed', 0)} failed); "
          f"{'MC test set: %d runs' % len(Zm) if have_mc else 'no MC test set'}; gauges: {', '.join(names)}")
    Y, labels = outputs(A, names)
    degrees = list(range(1, args.pmax + 1))

    # ---------------------------------------------------------------- fit scalar QoIs
    fits, best, loo = B.fit_best_degree(I.KINDS, Z, Y, degrees, args.min_ratio)
    print(f"degrees fitted: {sorted(fits)} (terms: {[fits[p].P for p in sorted(fits)]})")
    mean, var = gather(fits, best, "mean"), gather(fits, best, "variance")
    S1, ST = gather(fits, best, "sobol_first"), gather(fits, best, "sobol_total")
    Zs = prior_germ(args.n_surrogate, args.seed + 1)
    Ys = predict_best(fits, best, Zs)                               # PCE sampled over the prior
    pct = np.nanpercentile(Ys, PCTS, axis=0)
    if have_mc:
        Ym, _ = outputs(M, names)
        Yhat = predict_best(fits, best, Zm)
        test_r2 = np.array([r2(Ym[:, k], Yhat[:, k]) for k in range(Y.shape[1])])
        mc_mean, mc_std = np.nanmean(Ym, 0), np.nanstd(Ym, 0)
        mc_se = mc_std / np.sqrt(np.isfinite(Ym).sum(0))
        mc_pct = np.nanpercentile(Ym, PCTS, axis=0)

    # ---------------------------------------------------------------- tables
    out.mkdir(parents=True, exist_ok=True)
    head = ["qoi", "gauge", "degree", "n_fit", "loo_rel_err", "pce_mean", "pce_std"] + [f"pce_p{p:g}" for p in PCTS]
    if have_mc:
        head += ["test_r2", "mc_mean", "mc_mean_se", "mc_std"] + [f"mc_p{p:g}" for p in PCTS]
    lines = [",".join(head)]
    for k, (q, g) in enumerate(labels):
        row = [q, g, int(best[k]), int(fits[int(best[k])].n_fit[k]), loo[k], mean[k], np.sqrt(var[k])] + list(pct[:, k])
        if have_mc:
            row += [test_r2[k], mc_mean[k], mc_se[k], mc_std[k]] + list(mc_pct[:, k])
        lines.append(",".join(str(v) if isinstance(v, (str, int, np.integer)) else f"{v:.6g}" for v in row))
    exc = ["gauge," + ",".join(f"pce_P(eta_max>{t:g}),mc_P(eta_max>{t:g})" if have_mc else f"pce_P(eta_max>{t:g})"
                               for t in args.thresholds)]
    for k, (q, g) in enumerate(labels):
        if q != "eta_max":
            continue
        vals = []
        for t in args.thresholds:
            vals.append(f"{np.mean(Ys[:, k] > t):.4g}")
            if have_mc:
                vals.append(f"{np.mean(Ym[:, k] > t):.4g}")
        exc.append(",".join([g] + vals))
    (out / "summary.csv").write_text("\n".join(lines) + "\n")
    (out / "exceedance.csv").write_text("\n".join(exc) + "\n")
    for nm, S in (("S1", S1), ("ST", ST)):
        rows = ["qoi,gauge," + ",".join(I.NAMES)]
        rows += [f"{q},{g}," + ",".join(f"{v:.4f}" for v in S[:, k]) for k, (q, g) in enumerate(labels)]
        (out / f"sobol_{nm}.csv").write_text("\n".join(rows) + "\n")
    rows = ["qoi,gauge,input_i,input_j,S_ij"]
    for p, m in fits.items():
        S2 = m.sobol_second()
        for k, (q, g) in enumerate(labels):
            if best[k] != p:
                continue
            for (i, j), v in sorted(S2.items(), key=lambda kv: -np.nan_to_num(kv[1][k]))[:5]:
                rows.append(f"{q},{g},{I.NAMES[i]},{I.NAMES[j]},{v[k]:.4f}")
    (out / "sobol_S2.csv").write_text("\n".join(rows) + "\n")

    # ---------------------------------------------------------------- figures
    ng = len(names)
    for q in SCALAR_QOIS:
        cols = [k for k, (qq, _) in enumerate(labels) if qq == q]
        lab, unit = C.QOIS[q]
        for nm, S in (("ST", ST), ("S1", S1)):
            fig, ax = plt.subplots(figsize=(1.0 * I.D + 3, 0.45 * ng + 2))
            im = ax.imshow(S[:, cols].T, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set_xticks(range(I.D), I.NAMES, rotation=45, ha="right")
            ax.set_yticks(range(ng), [f"{names[i]} (p={best[c]}, LOO {loo[c]:.2g})" for i, c in enumerate(cols)])
            for i, c in enumerate(cols):
                for j in range(I.D):
                    ax.text(j, i, f"{S[j, c]:.2f}", ha="center", va="center", fontsize=7,
                            color="w" if S[j, c] < 0.5 else "k")
            fig.colorbar(im, ax=ax, label=nm)
            ax.set_title(f"PCE Sobol {nm}: {lab}")
            C.save(fig, out / "sobol" / f"{q}_{nm}.png")
        if have_mc:
            fig, ax = plt.subplots(figsize=(6, 6))
            for c in cols:
                ax.plot(Ym[:, c], Yhat[:, c], ".", ms=2, alpha=0.4, label=f"{labels[c][1]} (R2 {test_r2[c]:.3f})")
            lo = np.nanmin([np.nanmin(Ym[:, cols]), np.nanmin(Yhat[:, cols])])
            hi = np.nanmax([np.nanmax(Ym[:, cols]), np.nanmax(Yhat[:, cols])])
            ax.plot([lo, hi], [lo, hi], "k-", lw=0.8)
            ax.set_xlabel(f"simulation (MC runs) [{unit}]")
            ax.set_ylabel(f"PCE prediction [{unit}]")
            ax.set_title(f"PCE validation on {len(Zm)} MC runs: {lab}")
            ax.legend(fontsize=6, markerscale=4)
            C.save(fig, out / "validation" / f"{q}.png")

            fig, axs = plt.subplots(1, 2, figsize=(12, 0.3 * ng + 3))
            yy = np.arange(ng)
            axs[0].errorbar(mc_mean[cols], yy + 0.15, xerr=1.96 * mc_se[cols], fmt="o", label="MC (95 % CI)")
            axs[0].plot(mean[cols], yy - 0.15, "s", label="PCE")
            axs[1].plot(mc_std[cols], yy + 0.15, "o", label="MC")
            axs[1].plot(np.sqrt(var[cols]), yy - 0.15, "s", label="PCE")
            for a, t in zip(axs, ("mean", "standard deviation")):
                a.set_yticks(yy, names)
                a.set_xlabel(f"{t} [{unit}]")
                a.legend()
                a.grid(alpha=0.3)
            fig.suptitle(f"{lab}: PCE ({len(Z)} runs) vs Monte Carlo ({len(Zm)} runs)")
            C.save(fig, out / "compare" / f"{q}.png")

    # ---------------------------------------------------------------- time series
    tg = A.tg
    idx = [A.names.index(g) for g in names]
    Yts = A.R["eta_ts"][:, idx, :].reshape(len(Z), -1).astype(float)
    tfits, tbest, _ = B.fit_best_degree(I.KINDS, Z, Yts, degrees, args.min_ratio)
    tmean = gather(tfits, tbest, "mean").reshape(ng, -1)
    tstd = np.sqrt(gather(tfits, tbest, "variance")).reshape(ng, -1)
    if have_mc:
        midx = [M.names.index(g) for g in names]
        mts = M.R["eta_ts"][:, midx, :].astype(float)
        mmean, mstd = mts.mean(0), mts.std(0)
    for i, g in enumerate(names):
        fig, ax = plt.subplots(figsize=(10, 4))
        tm = tg / 60
        ax.fill_between(tm, tmean[i] - 2 * tstd[i], tmean[i] + 2 * tstd[i], alpha=0.3, label="PCE mean +- 2 std")
        ax.plot(tm, tmean[i], lw=1.5, label="PCE mean")
        if have_mc:
            ax.plot(tm, mmean[i], "k--", lw=1, label=f"MC mean ({len(Zm)} runs)")
            ax.plot(tm, mmean[i] - 2 * mstd[i], "k:", lw=0.8)
            ax.plot(tm, mmean[i] + 2 * mstd[i], "k:", lw=0.8, label="MC mean +- 2 std")
        ax.set_xlabel("time [min]")
        ax.set_ylabel("eta [m]")
        ax.set_title(f"{g}: PCE ({len(Z)} runs) vs Monte Carlo")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        C.save(fig, out / "timeseries" / f"{g}.png")

    # ---------------------------------------------------------------- convergence
    if not args.no_convergence:
        if have_mc:
            Zt, Yt, Ztr, Ytr, test = Zm, Ym, Z, Y, f"{len(Zm)} MC runs"
        else:                                                    # hold out 10 % of the design (as in the notebook)
            perm = np.random.default_rng(args.seed).permutation(len(Z))
            nt = max(len(Z) // 10, 1)
            Zt, Yt, Ztr, Ytr, test = Z[perm[:nt]], Y[perm[:nt]], Z[perm[nt:]], Y[perm[nt:]], f"{nt} held-out runs"
        rows = convergence(Ztr, Ytr, Zt, Yt, labels, degrees, args.min_ratio, args.reps, args.seed)
        (out / "convergence.csv").write_text("qoi,degree,terms,n_train,median_rel_rmse\n"
                                             + "\n".join(f"{q},{p},{P},{N},{e:.5g}" for q, p, P, N, e in rows) + "\n")
        for q in SCALAR_QOIS:
            fig, ax = plt.subplots(figsize=(8, 5))
            n_pos = 0
            for p in degrees:
                pts = [(N, e) for qq, pp, _, N, e in rows if qq == q and pp == p and np.isfinite(e) and e > 0]
                if pts:
                    ax.plot(*zip(*pts), "o-", label=f"p = {p} ({B.n_terms(I.D, p)} terms)")
                    n_pos += len(pts)
            if not n_pos:                                        # e.g. a constant QoI: nothing to plot
                plt.close(fig)
                continue
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("training runs N")
            ax.set_ylabel("relative RMSE on test set (median over gauges)")
            ax.set_title(f"PCE convergence: {C.QOIS[q][0]} (test: {test})")
            ax.legend()
            ax.grid(alpha=0.3, which="both")
            C.save(fig, out / "convergence" / f"{q}.png")

    # ---------------------------------------------------------------- console summary
    print(f"\n{'qoi':10s} {'gauge':26s} {'p':>2s} {'LOO':>8s}" + (f" {'test R2':>8s}" if have_mc else "")
          + f" {'PCE mean':>10s} {'PCE std':>9s}" + (f" {'MC mean':>10s} {'MC std':>9s}" if have_mc else "")
          + "  largest ST")
    for k, (q, g) in enumerate(labels):
        top = np.argsort(-np.nan_to_num(ST[:, k]))[:2]
        s = f"{q:10s} {g:26s} {best[k]:2d} {loo[k]:8.2g}" + (f" {test_r2[k]:8.3f}" if have_mc else "")
        s += f" {mean[k]:10.4g} {np.sqrt(var[k]):9.3g}" + (f" {mc_mean[k]:10.4g} {mc_std[k]:9.3g}" if have_mc else "")
        print(s + "  " + ", ".join(f"{I.NAMES[j]} {ST[j, k]:.2f}" for j in top))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
