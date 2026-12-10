"""Post-process Monte Carlo results written by mc_tsunami.py.

Only gauges with a deterministic-run or an observed record are analysed (--all-gauges for all).
Quantities of interest (QoI), per gauge:
    eta_max, eta_min   peak crest / trough [m]            amp      eta_max - eta_min [m]
    t_arrival          first |eta - eta(0)| > 0.1 m [s]       t_peak   time of eta_max [s]
    rms                rms of eta over the run [m]         (rms is a proxy for wave energy)

Output layout (under --out, default figures/analysis/), one file per gauge and quantity:
    summary/summary.csv, exceedance.csv       statistics of every QoI; P(eta_max > thresholds)
    timeseries/<gauge>.png                    ensemble band + observed / deterministic record
    histograms/<qoi>/<gauge>.png              distribution of the QoI (peak crest: observed window + observed peak)
    sensitivity/spearman/<qoi>.png            rank correlation with the sampled source parameters
    sensitivity/sobol/<qoi>/<gauge>.png       Sobol S1/ST (see mc_sobol.py), plus <qoi>_heatmap.png and <qoi>.csv
Convergence of the estimators is in mc_convergence.py.

Usage: python mc_analyze.py [--results results] [--out figures/analysis] [--no-sobol]
"""
import argparse
from pathlib import Path

import numpy as np

import mc_common as C
from mc_common import QOIS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(C.paths.MC_RESULTS))
    ap.add_argument("--out", default=str(C.paths.MC_FIGURES / "analysis"))
    ap.add_argument("--no-deterministic", action="store_true", help="do not overlay the deterministic USGS run")
    ap.add_argument("--all-gauges", action="store_true", help="also analyse gauges without observed or deterministic data")
    ap.add_argument("--no-sobol", action="store_true", help="skip the Sobol analysis (slowest part)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 1.0, 2.0, 3.0],
                    help="eta_max thresholds [m] for exceedance probabilities")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A = C.load_all(a.results, a.all_gauges, a.no_deterministic)
    R, s, names, tg, obs, det, n = A.R, A.s, A.names, A.tg, A.obs, A.det, A.n
    ng = len(names)
    out = Path(a.out)
    print(f"{n} samples, {ng} gauges: {', '.join(names)}\n")

    # ---- statistics of every QoI
    rows = []
    for key, (lab, unit) in QOIS.items():
        x = R[key]
        mu, sd = np.nanmean(x, 0), np.nanstd(x, 0, ddof=1)
        lo, md, hi = np.nanpercentile(x, [2.5, 50, 97.5], axis=0)
        print(f"{key} - {lab} [{unit}]  (mean, std, CV, 2.5/50/97.5 %, std. error of mean)")
        for j, nm in enumerate(names):
            print(f"  {nm:28s} {mu[j]:9.3f} {sd[j]:8.3f} {sd[j]/abs(mu[j]) if mu[j] else np.nan:6.2f}  "
                  f"{lo[j]:8.3f} {md[j]:8.3f} {hi[j]:8.3f}   se {sd[j]/np.sqrt(np.isfinite(x[:, j]).sum()):.3f}")
            rows.append((key, nm, mu[j], sd[j], lo[j], md[j], hi[j]))
        print()
    (out / "summary").mkdir(parents=True, exist_ok=True)
    with open(out / "summary" / "summary.csv", "w") as f:
        f.write("qoi,gauge,mean,std,p2.5,p50,p97.5\n")
        f.writelines(",".join(map(str, r)) + "\n" for r in rows)

    # ---- exceedance probabilities of the peak crest
    print("P(eta_max > threshold)   +/- binomial std. error")
    print(f"  {'gauge':28s}" + "".join(f"{th:>14.1f} m" for th in a.thresholds))
    erows = []
    for j, nm in enumerate(names):
        p = np.array([(R["eta_max"][:, j] > th).mean() for th in a.thresholds])
        se = np.sqrt(p * (1 - p) / n)
        print(f"  {nm:28s}" + "".join(f"{pi:9.3f}+/-{si:.3f}" for pi, si in zip(p, se)))
        erows.append([nm] + [f"{v:.4f}" for v in p])
    print()
    with open(out / "summary" / "exceedance.csv", "w") as f:
        f.write("gauge," + ",".join(f"P_gt_{th}" for th in a.thresholds) + "\n")
        f.writelines(",".join(r) + "\n" for r in erows)

    # ---- observed vs ensemble peak over the observed window
    peak = {}          # gauge -> (observed peak, ensemble peaks over the same window, window end [s])
    for nm, (to, eo) in obs.items():
        peak[nm] = (C.obs_peak(to, eo), C.window_peak(R["eta_ts"][:, names.index(nm), :], tg, to[-1]), to[-1])
    if peak:
        print("observed vs ensemble peak eta over the observed window (15 min to end of record)")
        for nm, (po, x, te) in peak.items():
            print(f"  {nm:28s} to {te/60:5.0f} min: observed {po:6.2f} m, ensemble {np.percentile(x,2.5):6.2f} / "
                  f"{np.median(x):6.2f} / {np.percentile(x,97.5):6.2f} m, fraction of samples below observed {np.mean(x < po):.2f}")
        print()

    # ---- time series, one figure per gauge
    for j, nm in enumerate(names):
        lo, md, hi = np.percentile(R["eta_ts"][:, j, :], [2.5, 50, 97.5], axis=0)
        fig, A_ = plt.subplots(figsize=(6.5, 3.6))
        A_.fill_between(tg / 3600, lo, hi, alpha=.3, label="ensemble 95 %")
        A_.plot(tg / 3600, md, label="ensemble median")
        if nm in obs:
            A_.plot(obs[nm][0] / 3600, obs[nm][1], "r", lw=.8, label="observed")
        if nm in det:
            A_.plot(det[nm][0] / 3600, det[nm][1], "k--", lw=.8, label="deterministic USGS run")
        A_.set_xlim(0, tg[-1] / 3600); A_.set_xlabel("t [h]"); A_.set_ylabel("eta [m]"); A_.set_title(nm, fontsize=10)
        A_.legend(fontsize=7)
        C.save(fig, out / "timeseries" / f"{nm}.png")

    # ---- histograms, one figure per QoI and gauge
    for key, (lab, unit) in QOIS.items():
        for j, nm in enumerate(names):
            win = key == "eta_max" and nm in peak
            x = peak[nm][1] if win else R[key][:, j]
            x = x[np.isfinite(x)]
            fig, A_ = plt.subplots(figsize=(4.6, 3.3))
            A_.hist(x, bins=25, color="C0", alpha=.8)
            A_.axvline(np.mean(x), color="k", lw=1, label="mean")
            A_.set_title(nm + (f" (window to {peak[nm][2]/60:.0f} min)" if win else ""), fontsize=9)
            if win:
                A_.axvline(peak[nm][0], color="r", lw=1.5, label="observed")
            A_.legend(fontsize=7); A_.set_xlabel(f"{lab} [{unit}]"); A_.set_ylabel("samples")
            C.save(fig, out / "histograms" / key / f"{nm}.png")

    # ---- Spearman rank correlation with the sampled parameters, one heat map per QoI
    ps = [p for p in C.PARAMS if p in s]
    for key, (lab, unit) in QOIS.items():
        M = np.array([[C.spearman(s[p], R[key][:, j]) for p in ps] for j in range(ng)])
        fig, A_ = plt.subplots(figsize=(7, 0.4 * ng + 1.5))
        im = A_.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        A_.set_xticks(range(len(ps)), ps, rotation=45); A_.set_yticks(range(ng), names)
        for i in range(ng):
            for l in range(len(ps)):
                A_.text(l, i, f"{M[i, l]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, label=f"Spearman rho ({lab})")
        C.save(fig, out / "sensitivity" / "spearman" / f"{key}.png")

    # ---- Sobol indices
    if not a.no_sobol:
        import mc_sobol
        mc_sobol.run(A, out)
    print("figures ->", out)


if __name__ == "__main__":
    main()
