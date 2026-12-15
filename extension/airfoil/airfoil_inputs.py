"""Uncertain inputs of the airfoil UQ study, their distributions, and sampling / design rules.

Three independent inputs (one per category of the extension proposal: free stream, equation of
state, geometry):
    mach        uniform   free-stream Mach number around the T20 transonic case (M = 0.85)
    gamma       uniform   ratio of specific heats (equation-of-state uncertainty)
    thickness   normal    airfoil thickness t_c (NACA 0012: 0.12), a manufacturing tolerance

Edit INPUTS to change the ranges or add inputs (and pass the new input to the model in
airfoil_runs.evaluate_one). The free-stream density and pressure are not inputs: the
non-dimensional QoIs (Cp, c_d, Mach) of the Euler equations do not depend on them.

Mirrors ../pce/pce_inputs.py: physical inputs X (n, d); standard ("germ") coordinates for the
PCE: uniform -> [-1, 1], normal -> N(0, 1).
"""
import numpy as np
from scipy import stats

INPUTS = [  # name, kind, (a, b): uniform bounds or normal (mean, sd)
    ("mach", "uniform", (0.82, 0.88)),
    ("gamma", "uniform", (1.37, 1.43)),
    ("thickness", "normal", (0.12, 0.003)),
]
NAMES = [n for n, _, _ in INPUTS]
KINDS = [k for _, k, _ in INPUTS]
D = len(INPUTS)


def to_germ(X):
    """Physical inputs (n, d) -> standard coordinates: uniform -> [-1, 1], normal -> N(0, 1)."""
    X = np.atleast_2d(X)
    Z = np.empty_like(X, dtype=float)
    for j, (_, kind, (a, b)) in enumerate(INPUTS):
        Z[:, j] = (2 * X[:, j] - (a + b)) / (b - a) if kind == "uniform" else (X[:, j] - a) / b
    return Z


def from_unit(U):
    """Points of the unit cube (n, d) -> physical inputs, by the inverse CDF of each input."""
    U = np.atleast_2d(U)
    X = np.empty_like(U, dtype=float)
    for j, (_, kind, (a, b)) in enumerate(INPUTS):
        X[:, j] = a + (b - a) * U[:, j] if kind == "uniform" else stats.norm.ppf(U[:, j], a, b)
    return X


def mc_sample(i, seed=0):
    """Monte Carlo sample number i: its own random stream, so samples can be added later and any
    sample redrawn (independent of how many were drawn before)."""
    rng = np.random.default_rng([seed, i])
    return from_unit(np.clip(rng.random((1, D)), 1e-12, 1 - 1e-12))[0]


def design(n, rule="lhs", seed=0):
    """n PCE design points (physical inputs, (n, d)); same (n, rule, seed) -> same points.
    lhs: Latin hypercube (as ../pce), sobol: scrambled Sobol, random: plain Monte Carlo."""
    if rule == "lhs":
        U = stats.qmc.LatinHypercube(D, optimization="random-cd", seed=seed).random(n)
    elif rule == "sobol":
        U = stats.qmc.Sobol(D, scramble=True, seed=seed).random(n)
    elif rule == "random":
        U = np.random.default_rng(seed).random((n, D))
    else:
        raise ValueError("rule must be lhs, sobol or random")
    return from_unit(np.clip(U, 1e-12, 1 - 1e-12))
