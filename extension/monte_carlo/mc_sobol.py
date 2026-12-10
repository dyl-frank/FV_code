"""Sobol sensitivity indices of the gauge QoIs to the sampled source parameters.

Method (needs no extra simulations): fit a polynomial surrogate (degree and ridge chosen by
leave-one-out error) of the QoI on the independent prior inputs of the existing Monte Carlo
samples, then evaluate first-order (S1) and total (ST) indices on the surrogate with the Saltelli
pick-freeze design and Jansen's estimators (N base points, N*(d+2) surrogate evaluations).
Inputs are drawn from the prior itself (tohoku.priors.sample), so their independence is exact.

Reported per QoI and gauge: S1, ST with 95 % bootstrap intervals (over the pick-freeze sample only:
the surrogate error is NOT included, judge it with the leave-one-out R2), and as a model-free
cross-check S1 from the raw samples (noise-corrected binned conditional means).
Valid for the 'tohoku' prior only (inputs independent); the 'future' prior correlates L and W.
Needs a few hundred samples; with fewer the surrogate R2 will say so.
"""
from itertools import combinations_with_replacement

import numpy as np

import mc_common as C


def features(Z, deg):
    cols = [np.ones(len(Z))]
    for p in range(1, deg + 1):
        for comb in combinations_with_replacement(range(Z.shape[1]), p):
            cols.append(np.prod(Z[:, comb], axis=1))
    return np.column_stack(cols)


class Surrogate:
    """Ridge polynomial regression on standardised inputs; degree/ridge picked by exact LOO error."""

    def __init__(self, X, y, degrees=(1, 2, 3), ridges=(1e-8, 1e-6, 1e-4, 1e-2, 1e-1)):
        self.mu, self.sd = X.mean(0), X.std(0)
        Z = (X - self.mu) / self.sd
        n, d = Z.shape
        best = None
        for deg in degrees:
            P = features(Z, deg)
            if P.shape[1] > n - 5:
                continue
            for lam in ridges:
                pen = lam * n * np.eye(P.shape[1]); pen[0, 0] = 0
                G = np.linalg.solve(P.T @ P + pen, P.T)         # (p, n)
                h = np.einsum("ij,ji->i", P, G)
                coef = G @ y
                loo = (y - P @ coef) / (1 - h)
                mse = np.mean(loo ** 2)
                if best is None or mse < best[0]:
                    best = (mse, deg, lam, coef)
        self.loo_mse, self.deg, self.lam, self.coef = best
        self.r2_loo = 1 - self.loo_mse / np.var(y)

    def __call__(self, X):
        return features((X - self.mu) / self.sd, self.deg) @ self.coef


def pick_freeze(model, A, B):
    d = A.shape[1]
    fA, fB = model(A), model(B)
    fAB = []
    for i in range(d):
        ABi = A.copy(); ABi[:, i] = B[:, i]
        fAB.append(model(ABi))
    return fA, fB, np.array(fAB)


def indices(fA, fB, fAB, rows):
    f0 = np.concatenate([fA[rows], fB[rows]])
    V = f0.var()
    S1 = 1 - np.mean((fB[rows] - fAB[:, rows]) ** 2, axis=1) / (2 * V)
    ST = np.mean((fA[rows] - fAB[:, rows]) ** 2, axis=1) / (2 * V)
    return S1, ST


def binned_s1(X, y, bins=None):
    """Model-free first-order index: Var(E[y|x_i]) from quantile bins, minus the within-bin noise bias."""
    n, d = X.shape
    k = bins or int(np.clip(n // 30, 4, 12))
    V = y.var(ddof=1)
    out = []
    for i in range(d):
        edges = np.quantile(X[:, i], np.linspace(0, 1, k + 1))
        b = np.clip(np.searchsorted(edges, X[:, i], side="right") - 1, 0, k - 1)
        m = np.array([y[b == j].mean() for j in range(k)])
        w = np.array([(b == j).sum() for j in range(k)]) / n
        within = sum(((y[b == j] - m[j]) ** 2).sum() for j in range(k)) / (n - k)
        out.append((np.sum(w * (m - y.mean()) ** 2) - (k - 1) / n * within) / V)
    return np.array(out)


def sobol_for(X, y, n_base=8000, boot=200, seed=0, inputs_sampler=None):
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    if len(y) < 30 or y.std() == 0:
        return None
    m = Surrogate(X, y)
    A, B = inputs_sampler(n_base, seed), inputs_sampler(n_base, seed + 1)
    fA, fB, fAB = pick_freeze(m, A, B)
    rng = np.random.default_rng(seed)
    S1, ST = indices(fA, fB, fAB, np.arange(n_base))
    bs = np.array([np.concatenate(indices(fA, fB, fAB, rng.integers(0, n_base, n_base))) for _ in range(boot)])
    d = X.shape[1]
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return dict(S1=S1, ST=ST, S1_ci=(lo[:d], hi[:d]), ST_ci=(lo[d:], hi[d:]), S1_data=binned_s1(X, y),
                r2=m.r2_loo, deg=m.deg, n=len(y))


def run(A, out, n_base=8000, boot=200, seed=0):
    """Sobol analysis of every QoI and gauge of the loaded ensemble A (mc_common.load_all). Writes
    out/sensitivity/sobol/<qoi>/<gauge>.png, <qoi>_heatmap.png and <qoi>.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if A.cfg.get("mode", "tohoku") != "tohoku":
        print("Sobol: skipped (only the 'tohoku' prior has independent inputs)")
        return
    ins = C.SOBOL_INPUTS
    missing = [k for k in ins if k not in A.s]
    if missing:
        print("Sobol: skipped, samples lack", missing)
        return

    def tf(s):                                        # log of the lognormal potency; indices are invariant
        return np.column_stack([np.log10(s[k]) if k == "potency" else s[k] for k in ins])

    X = tf(A.s)
    sampler = lambda n, sd: tf(C.priors.sample(n, seed=1000 + sd))
    root = out / "sensitivity" / "sobol"
    root.mkdir(parents=True, exist_ok=True)
    if A.n < 200:
        print(f"Sobol: only {A.n} samples; the surrogate will be poor (see R2), use >= 200")
    print("Sobol indices (surrogate leave-one-out R2 in brackets)")
    for key, (lab, unit) in C.QOIS.items():
        rows, M1, MT, r2s = [], [], [], []
        for j, nm in enumerate(A.names):
            r = sobol_for(X, A.R[key][:, j], n_base, boot, seed, sampler)
            if r is None:
                M1.append(np.full(len(ins), np.nan)); MT.append(np.full(len(ins), np.nan)); r2s.append(np.nan)
                continue
            M1.append(r["S1"]); MT.append(r["ST"]); r2s.append(r["r2"])
            for i, p in enumerate(ins):
                rows.append((nm, p, r["S1"][i], r["S1_ci"][0][i], r["S1_ci"][1][i], r["ST"][i], r["ST_ci"][0][i],
                             r["ST_ci"][1][i], r["S1_data"][i], r["r2"], r["deg"], r["n"]))
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            x = np.arange(len(ins)); w = 0.38
            ax.bar(x - w / 2, r["S1"], w, label="S1", color="C0",
                   yerr=[r["S1"] - r["S1_ci"][0], r["S1_ci"][1] - r["S1"]], capsize=2)
            ax.bar(x + w / 2, r["ST"], w, label="ST", color="C1",
                   yerr=[r["ST"] - r["ST_ci"][0], r["ST_ci"][1] - r["ST"]], capsize=2)
            ax.plot(x - w / 2, r["S1_data"], "k.", ms=6, label="S1 from raw samples")
            ax.set_xticks(x, ins, rotation=40, ha="right"); ax.set_ylabel("Sobol index"); ax.axhline(0, color="k", lw=.5)
            ax.set_title(f"{nm}: {lab}   (surrogate R2 {r['r2']:.2f}, degree {r['deg']}, n {r['n']})", fontsize=9)
            ax.legend(fontsize=7)
            C.save(fig, root / key / f"{nm}.png")
        with open(root / f"{key}.csv", "w") as f:
            f.write("gauge,input,S1,S1_lo,S1_hi,ST,ST_lo,ST_hi,S1_from_samples,surrogate_R2_loo,degree,n_valid\n")
            f.writelines(",".join(str(v) if isinstance(v, (str, int)) else f"{v:.4g}" for v in r) + "\n" for r in rows)
        fig, axs = plt.subplots(1, 2, figsize=(11, 0.45 * len(A.names) + 1.8), sharey=True, layout="constrained")
        for ax, M, t in zip(axs, (M1, MT), ("S1 (first order)", "ST (total)")):
            im = ax.imshow(np.array(M), vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(ins)), ins, rotation=45, ha="right"); ax.set_title(f"{lab}: {t}", fontsize=10)
            for a_ in range(len(A.names)):
                for b_ in range(len(ins)):
                    v = M[a_][b_]
                    if np.isfinite(v):
                        ax.text(b_, a_, f"{v:.2f}", ha="center", va="center", fontsize=7, color="w" if v < .6 else "k")
        axs[0].set_yticks(range(len(A.names)), [f"{nm} [{r2:.2f}]" for nm, r2 in zip(A.names, r2s)])
        fig.colorbar(im, ax=axs, shrink=.8)
        C.save(fig, root / f"{key}_heatmap.png")
        print(f"  {key:10s} min surrogate R2 {np.nanmin(r2s):.2f}, mean {np.nanmean(r2s):.2f}; mean ST by input: "
              + ", ".join(f"{p} {v:.2f}" for p, v in zip(ins, np.nanmean(MT, axis=0))))
    print("Sobol figures ->", root)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(C.paths.MC_RESULTS))
    ap.add_argument("--out", default=str(C.paths.MC_FIGURES / "analysis"))
    ap.add_argument("--all-gauges", action="store_true")
    ap.add_argument("--n-base", type=int, default=8000)
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    from pathlib import Path
    run(C.load_all(a.results, a.all_gauges), Path(a.out), a.n_base, a.boot)
