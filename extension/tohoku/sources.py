"""Initial seabed displacement (= initial sea surface, instantaneous rupture) on the model grid.

    usgs_displacement     USGS/NEIC finite-fault model (325 subfaults)
    patch_displacement    one rectangular patch given as a dict (e.g. constants.BASELINE_FAULT)
    sample_displacement   sample i of a prior draw (priors.sample)
"""
import re
import urllib.request
from pathlib import Path

import numpy as np

from . import paths
from .geo import local_xy
from .okada import okada_uz
from .priors import okada_kwargs

USGS_FSP_URL = ("https://earthquake.usgs.gov/product/finite-fault/usp000hvnu/us/"
                "1539808472261/complete_inversion.fsp")


def load_usgs_fsp(path=paths.USGS_FSP):
    """Parse the USGS/NEIC finite-fault (.fsp) model of the 2011 Tohoku-Oki earthquake
    (Hayes 2011/2014, Mw 9.0, 3 segments, 325 subfaults, peak slip ~55 m).
    Downloaded once into data/source_models/ if missing. Returns a dict of arrays, one entry per
    subfault: lon, lat, depth [m, subfault center], slip [m], rake, strike, dip [deg], and the
    scalars length (along strike) and width (down dip) [m]."""
    path = Path(path)
    if not path.exists():
        print("USGS finite-fault model missing, downloading (one time) ...")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(USGS_FSP_URL, path)
    text = path.read_text().splitlines()
    head = " ".join(text[:30])
    dx = float(re.search(r"Dx\s*=\s*([\d.]+)\s*km", head).group(1)) * 1e3
    dz = float(re.search(r"Dz\s*=\s*([\d.]+)\s*km", head).group(1)) * 1e3
    cols = {k: [] for k in ("lon", "lat", "depth", "slip", "rake", "strike", "dip")}
    strike = dip = None
    for line in text:
        if line.startswith("%"):
            m = re.search(r"SEGMENT # \d+: STRIKE = ([\d.]+) deg DIP = ([\d.]+) deg", line)
            if m:
                strike, dip = float(m.group(1)), float(m.group(2))
            continue
        v = line.split()
        if len(v) < 9:
            continue
        lat, lon, _, _, z, slip, rake = (float(a) for a in v[:7])
        for k, val in zip(cols, (lon, lat, z * 1e3, slip, rake, strike, dip)):
            cols[k].append(val)
    out = {k: np.array(v) for k, v in cols.items()}
    out["length"], out["width"] = dx, dz
    return out


def usgs_displacement(X, Y, proj, slip_scale=1.0, model=None):
    """Vertical seabed displacement [m] at (X, Y) [m, in projection `proj`]: sum of Okada solutions
    of every USGS subfault, each with its own slip, rake, strike and dip."""
    m = model or load_usgs_fsp()
    uz = np.zeros_like(X, dtype=float)
    for i in range(m["slip"].size):
        if m["slip"][i] == 0.0:
            continue
        fx, fy = proj.to_xy(m["lon"][i], m["lat"][i])
        uz += okada_uz(X - fx, Y - fy, m["depth"][i], m["strike"][i], m["dip"][i], m["rake"][i],
                       m["length"], m["width"], m["slip"][i] * slip_scale)
    return uz


def patch_displacement(X, Y, proj, fault, slip_scale=1.0):
    """Single rectangular patch `fault` (dict with lon, lat, depth, strike, dip, rake, length,
    width, slip), offsets taken in the grid projection `proj`."""
    fx, fy = proj.to_xy(fault["lon"], fault["lat"])
    return okada_uz(X - fx, Y - fy, fault["depth"], fault["strike"], fault["dip"], fault["rake"],
                    fault["length"], fault["width"], fault["slip"] * slip_scale)


def sample_displacement(LON, LAT, s, i):
    """Prior sample i of s (priors.sample), offsets from its own centroid (geo.local_xy)."""
    x, y = local_xy(LON, LAT, s["lon"][i], s["lat"][i])
    return okada_uz(x, y, **okada_kwargs(s, i))
