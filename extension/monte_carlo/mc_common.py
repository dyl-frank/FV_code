"""Shared loading and helpers for mc_analyze.py, mc_convergence.py and mc_sobol.py."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tohoku import paths, priors                       # noqa: E402
from tohoku.gauges import SEISMIC_S, load_observed, load_run   # noqa: E402

QOIS = {                                   # key: (label, unit)
    "eta_max": ("peak crest", "m"), "eta_min": ("peak trough", "m"), "amp": ("peak-to-trough", "m"),
    "t_arrival": ("arrival time", "s"), "t_peak": ("time of peak", "s"), "rms": ("rms elevation", "m"),
}
PARAMS = ["potency", "length", "width", "slip", "strike", "dip", "rake", "depth", "lon", "lat"]
# independent inputs of the 'tohoku' prior (slip, depth, lon, lat are derived from them)
SOBOL_INPUTS = ["potency", "length", "width", "strike", "dip", "rake", "top_depth", "along", "cross"]


def save(fig, path):
    import matplotlib.pyplot as plt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def load_results(res):
    res = Path(res)
    files = sorted(res.glob("sample_*.npz"))
    if not files:
        sys.exit(f"no sample_*.npz in {res}")
    idx = np.array([int(f.stem.split("_")[1]) for f in files])
    d = [np.load(f) for f in files]
    R = {k: np.array([x[k] for x in d]) for k in d[0].files}
    s_all = dict(np.load(res / "samples.npz"))
    cfg = json.loads((res / "config.json").read_text()) if (res / "config.json").exists() else {}
    s = {k: v[idx] for k, v in s_all.items()}
    for k in ("top_depth", "along", "cross"):          # older runs did not store the independent inputs
        if k not in s and cfg:
            full = priors.sample(len(s_all["lon"]), mode=cfg["mode"], mw=cfg["mw"], seed=cfg["seed"])
            assert np.allclose(full["lon"], s_all["lon"]), "regenerated prior draws differ from samples.npz"
            s.update({q: full[q][idx] for q in ("top_depth", "along", "cross")})
            break
    meta = np.load(res / "meta.npz")
    return R, s, [str(n) for n in meta["names"]], meta["t_grid"], cfg


def obs_peak(t, e):
    return e[t >= SEISMIC_S].max()


def window_peak(eta_ts, tg, t_end):
    """Ensemble peak of eta over the observed window [SEISMIC_S, t_end] (from the stored series)."""
    m = (tg >= SEISMIC_S) & (tg <= t_end)
    return eta_ts[..., m].max(-1)


def derived(R, tg, thresh=0.1):
    """QoIs computed from the stored gauge series (60 s resolution by default). t_arrival is redefined
    relative to the initial elevation: first time |eta - eta(0)| > thresh, so that gauges inside the
    source area, where the initial uplift already exceeds the threshold, do not get an arrival of 0 s."""
    e = R["eta_ts"].astype(float)
    hit = np.abs(e - e[..., :1]) > thresh
    R["t_arrival"] = np.where(hit.any(-1), tg[hit.argmax(-1)], np.nan)
    R["t_peak"] = tg[e.argmax(-1)]
    R["rms"] = np.sqrt((e ** 2).mean(-1))


def select_gauges(R, names, keep):
    idx = [j for j, nm in enumerate(names) if nm in keep]
    for k, v in R.items():
        if v.ndim >= 2 and v.shape[1] == len(names):
            R[k] = v[:, idx]
    return [names[j] for j in idx]


def load_all(results, all_gauges=False, no_deterministic=False, verbose=True):
    """Everything the analysis scripts need. Unless all_gauges, keeps only gauges that have an
    observed or deterministic-run record."""
    R, s, names, tg, cfg = load_results(results)
    obs = load_observed(names, tg[-1])
    det = {} if no_deterministic else load_run(names)
    if not all_gauges:
        dropped = [nm for nm in names if nm not in obs and nm not in det]
        names = select_gauges(R, names, set(obs) | set(det))
        if dropped and verbose:
            print("dropped (no observed or deterministic data):", ", ".join(dropped))
    derived(R, tg, cfg.get("arrival_thresh", 0.1))
    return SimpleNamespace(R=R, s=s, names=names, tg=tg, cfg=cfg, obs=obs, det=det, n=R["eta_max"].shape[0])


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return np.corrcoef(ra, rb)[0, 1]
