"""Gauge locations, observed records and de-tiding.

Gauge sets
    DETERMINISTIC_GAUGES   main gauges (ringed on the gauge map)
    all_gauges()           the above + EXTRA_GAUGES + every row of the registry; recorded by the
                           deterministic run (tsunami/tsunami.py) and the Monte Carlo / PCE runs
    gauge_table()          the same gauges with their kind, record file and domain membership
                           (used by the gauge map and the ParaView markers)
Registry: data/observations/gauges.csv (name, lon, lat, file); `file` is relative to that folder.
"""
import csv
import gzip
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import paths
from .constants import DOMAIN, ORIGIN_UTC, TIDE_PERIODS_H

DETERMINISTIC_GAUGES = {"DART21418": (148.6983, 38.7178), "offshore_Sendai": (142.5, 38.2),
                        "Fukushima_NPP": (141.038889, 37.421389)}
# extra offshore points of the Monte Carlo runs (positions are guesses, edit them)
EXTRA_GAUGES = {
    "offshore_Miyagi": (142.2, 38.3),
    "offshore_Iwate": (142.3, 39.5),
    "offshore_Ibaraki": (141.2, 36.3),
    "offshore_Hokkaido": (143.5, 42.0),
}
SEISMIC_S = 900.0      # observed records before this are dominated by seismic waves, not the tsunami


# ---------------------------------------------------------------- registry
def read_registry(path=paths.GAUGE_REGISTRY):
    """Rows of the gauge registry: dict(name, lon, lat, file)."""
    with open(path) as f:
        return list(csv.DictReader(r for r in f if not r.startswith("#")))


def all_gauges():
    """{name: (lon, lat)} of every gauge recorded in the Monte Carlo runs (those outside the
    model domain are skipped by the model)."""
    g = dict(DETERMINISTIC_GAUGES)
    g.update(EXTRA_GAUGES)
    for r in read_registry():
        g.setdefault(r["name"], (float(r["lon"]), float(r["lat"])))
    return g


GAUGE_KINDS = ("DART", "NOWPHAS", "virtual")     # fixed order: DART buoys, NOWPHAS GPS buoys, points without a record
KIND_LABELS = {"DART": "DART bottom-pressure buoy", "NOWPHAS": "NOWPHAS GPS buoy",
               "virtual": "virtual gauge (no observation)"}


def gauge_kind(name):
    for k in ("DART", "NOWPHAS"):
        if name.startswith(k):
            return k
    return "virtual"


def gauge_table(bounds=DOMAIN):
    """One dict per gauge of all_gauges(): name, lon, lat, kind (GAUGE_KINDS), file (observed
    record or None), deterministic (one of the main gauges, DETERMINISTIC_GAUGES), in_domain (inside `bounds`)."""
    files = {r["name"]: (paths.OBSERVATIONS / r["file"] if r["file"] else None) for r in read_registry()}
    lon_min, lon_max, lat_min, lat_max = bounds
    return [dict(name=n, lon=lon, lat=lat, kind=gauge_kind(n), file=files.get(n),
                 deterministic=n in DETERMINISTIC_GAUGES,
                 in_domain=lon_min <= lon <= lon_max and lat_min <= lat <= lat_max)
            for n, (lon, lat) in all_gauges().items()]


def load_observed(names, tmax=np.inf):
    """Observed de-tided records of the registry gauges in `names`: {name: (t [s], eta [m])}."""
    obs = {}
    for r in read_registry():
        f = paths.OBSERVATIONS / r["file"] if r["file"] else None
        if r["name"] in names and f is not None and f.exists():
            t, e = np.loadtxt(f, unpack=True)
            m = t <= tmax
            obs[r["name"]] = (t[m], e[m])
    return obs


def load_run(names, path=paths.TSUNAMI_OUT / "gauges.npz"):
    """Gauge series {name: (t, eta)} of a deterministic run (default: tsunami/output_tsunami), if present."""
    if not Path(path).exists():
        return {}
    d = np.load(path)
    return {str(n): (d["t"], d["eta"][i]) for i, n in enumerate(d["names"]) if str(n) in names}


# ---------------------------------------------------------------- de-tiding and raw records
def detide(t, z, fit_start=-np.inf, fit_end=-300.0, periods_h=TIDE_PERIODS_H):
    """Least-squares fit of constant + linear drift + tidal harmonics to the samples with
    fit_start < t < fit_end [s after origin] (before the earthquake), subtracted everywhere."""
    def design(tt):
        cols = [np.ones_like(tt), tt / 86400.0]
        for P in periods_h:
            w = 2 * np.pi / (P * 3600.0)
            cols += [np.cos(w * tt), np.sin(w * tt)]
        return np.column_stack(cols)
    sel = (t > fit_start) & (t < fit_end)
    coef, *_ = np.linalg.lstsq(design(t[sel]), z[sel], rcond=None)
    return z - design(t) @ coef


DART_21418_URL = "https://www.ndbc.noaa.gov/data/historical/dart/21418t2011.txt.gz"


def load_ndbc_dart(path=paths.DART_21418_RAW, url=DART_21418_URL):
    """Raw NDBC historical DART file (downloaded once if missing): t [s after origin], water-column height [m]."""
    path = Path(path)
    if not path.exists():
        print("DART record missing, downloading from NDBC (one time) ...")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    t, h = [], []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            v = line.split()
            if len(v) < 8 or float(v[7]) > 9000:               # 9999 = missing
                continue
            dt = datetime(*(int(a) for a in v[:6]), tzinfo=timezone.utc)
            t.append((dt - ORIGIN_UTC).total_seconds())
            h.append(float(v[7]))
    t, h = np.array(t), np.array(h)
    order = np.argsort(t)
    return t[order], h[order]
