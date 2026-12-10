"""The nine independent inputs of the 'tohoku' prior, the experimental design, and the source they define.

The prior (tohoku/priors.py, 'tohoku' mode) draws nine independent inputs and derives the rest:
    log10_potency  normal   (TOHOKU['log10_potency'])
    length, width, strike, dip, rake, top_depth   uniform (TOHOKU bounds)
    along, cross   normal, mean 0 (TOHOKU['sd_along'], ['sd_cross'])
    -> slip = potency / (L W), Mw, centroid lon / lat / depth   (same formulas as priors.sample)
The distributions are read from priors.TOHOKU, so they stay in step with the Monte Carlo prior.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tohoku import priors                                     # noqa: E402
from tohoku.geo import shift                                  # noqa: E402

_T = priors.TOHOKU
INPUTS = [  # name, kind, (a, b): uniform bounds or normal (mean, sd)
    ("log10_potency", "normal", _T["log10_potency"]),
    ("length", "uniform", _T["length"]),
    ("width", "uniform", _T["width"]),
    ("strike", "uniform", _T["strike"]),
    ("dip", "uniform", _T["dip"]),
    ("rake", "uniform", _T["rake"]),
    ("top_depth", "uniform", _T["top_depth"]),
    ("along", "normal", (0.0, _T["sd_along"])),
    ("cross", "normal", (0.0, _T["sd_cross"])),
]
NAMES = [n for n, _, _ in INPUTS]
KINDS = [k for _, k, _ in INPUTS]
D = len(INPUTS)
MU_TOHOKU = 40e9                                               # rigidity of the 'tohoku' prior (Mw only)


def to_germ(X):
    """Physical inputs (n, 9) -> standard coordinates: uniform -> [-1, 1], normal -> N(0, 1)."""
    X = np.atleast_2d(X)
    Z = np.empty_like(X, dtype=float)
    for j, (_, kind, (a, b)) in enumerate(INPUTS):
        Z[:, j] = (2 * X[:, j] - (a + b)) / (b - a) if kind == "uniform" else (X[:, j] - a) / b
    return Z


def from_unit(U):
    """Points of the unit cube (n, 9) -> physical inputs, by the inverse CDF of each input."""
    U = np.atleast_2d(U)
    X = np.empty_like(U, dtype=float)
    for j, (_, kind, (a, b)) in enumerate(INPUTS):
        X[:, j] = a + (b - a) * U[:, j] if kind == "uniform" else stats.norm.ppf(U[:, j], a, b)
    return X


def design(n, rule="lhs", seed=0):
    """n design points (physical inputs, (n, 9)). The same (n, rule, seed) always gives the same points.
    lhs    : Latin hypercube (as in PCE_Sensitivity_Analy), optimised against correlations
    sobol  : scrambled Sobol sequence (balanced for n = 2^k)
    random : plain Monte Carlo draws"""
    if rule == "lhs":
        U = stats.qmc.LatinHypercube(D, optimization="random-cd", seed=seed).random(n)
    elif rule == "sobol":
        U = stats.qmc.Sobol(D, scramble=True, seed=seed).random(n)
    elif rule == "random":
        U = np.random.default_rng(seed).random((n, D))
    else:
        raise ValueError("rule must be lhs, sobol or random")
    return from_unit(np.clip(U, 1e-12, 1 - 1e-12))


def source(X):
    """Physical inputs (n, 9) -> source dict with the keys of priors.sample (arrays of length n)."""
    X = np.atleast_2d(X)
    lp, L, W, strike, dip, rake, top, along, cross = X.T
    potency = 10.0 ** lp
    slip = potency / (L * W)
    Mw = (np.log10(MU_TOHOKU * potency) - 9.05) / 1.5
    sd, cd = np.sin(np.radians(dip)), np.cos(np.radians(dip))
    lon, lat = shift(priors.TOP_LON, priors.TOP_LAT, strike, along)
    lon, lat = shift(lon, lat, strike + 90.0, cross + 0.5 * W * cd)
    depth = top + 0.5 * W * sd
    return dict(lon=lon, lat=lat, depth=depth, strike=strike, dip=dip, rake=rake, length=L, width=W,
                slip=slip, potency=potency, Mw=Mw, top_depth=top, along=along, cross=cross)


def inputs_of(s):
    """Source dict (priors.sample keys) -> physical inputs (n, 9)."""
    return np.column_stack([np.log10(s["potency"])] + [np.asarray(s[k]) for k in NAMES[1:]])
