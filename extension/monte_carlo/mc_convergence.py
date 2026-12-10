"""Convergence of the Monte Carlo estimators with the number of samples N.

For every QoI and gauge (the gauges mc_analyze.py analyses) one figure per kind:
  mean/         running mean with 95 % CLT band; grey = random reorderings of the samples
  stderr/       standard error of the mean vs N (log-log) against the N^-1/2 Monte Carlo rate:
                analytic s/sqrt(N) and the empirical spread of means of random subsets of size N
                (corrected for drawing without replacement: sqrt(1 - N/n)); fitted slope in the title
  percentiles/  bootstrap 95 % CIs of the 2.5 / 50 / 97.5 % percentiles (tails converge slowest)
  ks/           Kolmogorov-Smirnov distance of the N-sample CDF to the full-sample CDF
Layout: <out>/<qoi>/<kind>/<gauge>.png and <out>/<qoi>/table.csv with the N needed for a relative
standard error of 5, 2 and 1 % of the mean, N = (CV/tol)^2.
The reference is the full n-sample ensemble, so errors at N close to n are underestimated.
Samples where a QoI is undefined (e.g. no arrival) are left out for that gauge.

Usage: python mc_convergence.py [--results results] [--out figures/convergence] [--qoi eta_max amp ...]
"""
import argparse
from pathlib import Path

import numpy as np

import mc_common as C
from mc_common import QOIS


def running(x):
    k = np.arange(1, x.size + 1)
    m = np.cumsum(x) / k
    v = (np.cumsum(x**2) - k * m**2) / np.maximum(k - 1, 1)
    return k, m, np.sqrt(np.maximum(v, 0))


def subset_se(x, Ns, rng, reps):
    """Empirical std of the mean of random size-N subsets, with the finite-population correction."""
    n = x.size
    out = []
    for N in Ns:
        means = np.array([x[rng.choice(n, N, replace=False)].mean() for _ in range(reps)])
        out.append(means.std(ddof=1) / np.sqrt(max(1 - N / n, 1e-12)) if N < n else np.nan)
    return np.array(out)


def ks_to_full(x, Ns, order):
    xs = np.sort(x)
    F_full = np.searchsorted(xs, xs, side="right") / x.size
    d = []
    for N in Ns:
        s = np.sort(x[order[:N]])
        d.append(np.abs(np.searchsorted(s, xs, side="right") / N - F_full).max())
    return np.array(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(C.paths.MC_RESULTS))
    ap.add_argument("--out", default=str(C.paths.MC_FIGURES / "convergence"))
    ap.add_argument("--qoi", nargs="+", default=list(QOIS), choices=list(QOIS))
    ap.add_argument("--all-gauges", action="store_true")
    ap.add_argument("--no-deterministic", action="store_true", help="count the deterministic run as 'has data' or not")
    ap.add_argument("--boot", type=int, default=200, help="bootstrap / subset repetitions")
    ap.add_argument("--perms", type=int, default=30, help="random reorderings for the envelope")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A = C.load_all(a.results, a.all_gauges, a.no_deterministic)
    n_all = A.n
    if n_all < 20:
        raise SystemExit(f"need at least 20 samples, have {n_all}")
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    print(f"{n_all} samples, gauges: {', '.join(A.names)}")

    for key in a.qoi:
        lab, unit = QOIS[key]
        label = f"{lab} [{unit}]"
        rows = []
        print(f"\n{key} - {lab}\n{'gauge':28s} {'n':>5s} {'mean':>9s} {'std':>8s} {'CV':>6s} {'se(n)':>8s} {'slope':>6s}   N for rel. s.e. 5% / 2% / 1%")
        for j, nm in enumerate(A.names):
            x = A.R[key][:, j]
            x = x[np.isfinite(x)]
            n = x.size
            if n < 20 or x.std() == 0:
                print(f"{nm:28s} skipped ({n} valid samples)")
                continue
            Ns = np.unique(np.round(np.geomspace(5, n, 25)).astype(int))
            Ns_sub = Ns[Ns < n]
            k, m, sd = running(x)
            se_an = sd / np.sqrt(k)
            fn = lambda kind: out / key / kind / f"{nm}.png"

            # running mean
            fig, ax = plt.subplots(figsize=(5, 3.5))
            for _ in range(a.perms):
                ax.plot(*running(x[rng.permutation(n)])[:2], color="0.8", lw=.6)
            ax.fill_between(k[1:], (m - 1.96 * se_an)[1:], (m + 1.96 * se_an)[1:], alpha=.3, color="C0", label="95 % CLT band")
            ax.plot(k, m, color="C0", label="running mean"); ax.axhline(m[-1], color="k", lw=.6)
            ax.set_xscale("log"); ax.set_xlabel("N"); ax.set_ylabel(f"mean {label}"); ax.set_title(nm, fontsize=10)
            if m[-1] != 0:
                ax.set_ylim(sorted((m[-1] * 0.5, m[-1] * 1.5)))
            ax.legend(fontsize=7); C.save(fig, fn("mean"))

            # standard error vs N
            se_emp = subset_se(x, Ns_sub, rng, a.boot)
            ok = np.isfinite(se_emp) & (Ns_sub >= 10)
            slope = np.polyfit(np.log(Ns_sub[ok]), np.log(se_emp[ok]), 1)[0]
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.loglog(k[4:], se_an[4:], label=r"analytic $s/\sqrt{N}$")
            ax.loglog(Ns_sub, se_emp, "o", ms=3, label="subset spread")
            ax.loglog(k[4:], se_an[-1] * np.sqrt(n / k[4:]), "k--", lw=.8, label=r"$N^{-1/2}$")
            ax.set_xlabel("N"); ax.set_ylabel("std. error of the mean"); ax.set_title(f"{nm}  (slope {slope:.2f})", fontsize=10)
            ax.legend(fontsize=7); C.save(fig, fn("stderr"))

            # percentile CIs by bootstrap
            fig, ax = plt.subplots(figsize=(5, 3.5))
            for p, c in zip((2.5, 50, 97.5), ("C1", "C0", "C2")):
                lo, hi = [], []
                for N in Ns:
                    b = np.percentile(x[rng.integers(0, n, (a.boot, N))], p, axis=1)
                    lo.append(np.percentile(b, 2.5)); hi.append(np.percentile(b, 97.5))
                ax.fill_between(Ns, lo, hi, color=c, alpha=.3, label=f"{p} % percentile")
                ax.axhline(np.percentile(x, p), color=c, lw=.6)
            ax.set_xscale("log"); ax.set_xlabel("N"); ax.set_ylabel(label); ax.set_title(f"{nm}: 95 % bootstrap CIs", fontsize=10)
            ax.legend(fontsize=7); C.save(fig, fn("percentiles"))

            # KS distance to the full-sample CDF
            d = np.mean([ks_to_full(x, Ns_sub, rng.permutation(n)) for _ in range(20)], axis=0)
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.loglog(Ns_sub, d, "o-", ms=3, label="KS distance (mean of 20 orders)")
            ax.loglog(Ns_sub, 0.8 / np.sqrt(Ns_sub), "k--", lw=.8, label=r"$N^{-1/2}$")
            ax.set_xlabel("N"); ax.set_ylabel("KS distance to full-sample CDF"); ax.set_title(nm, fontsize=10)
            ax.legend(fontsize=7); C.save(fig, fn("ks"))

            cv = sd[-1] / abs(m[-1]) if m[-1] else np.nan
            need = [int(np.ceil((cv / t) ** 2)) for t in (.05, .02, .01)] if np.isfinite(cv) else [0, 0, 0]
            print(f"{nm:28s} {n:5d} {m[-1]:9.3f} {sd[-1]:8.3f} {cv:6.2f} {sd[-1]/np.sqrt(n):8.4f} {slope:6.2f}   {need[0]:6d} {need[1]:7d} {need[2]:7d}")
            rows.append([nm, n, m[-1], sd[-1], cv, sd[-1] / np.sqrt(n), slope, *need])
        with open(out / key / "table.csv", "w") as f:
            f.write("gauge,n_valid,mean,std,cv,stderr,slope,N_5pct,N_2pct,N_1pct\n")
            f.writelines(",".join(map(str, r)) + "\n" for r in rows)
    print("figures ->", out)


if __name__ == "__main__":
    main()
