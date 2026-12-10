"""Polynomial chaos expansion (PCE) with an orthonormal basis for independent uniform and normal inputs.

After the PCESurrogate of PCE_Sensitivity_Analy/PCE.ipynb (total-degree basis, least-squares fit,
moments and Sobol indices from the coefficients), with these changes:
  * mixed inputs: each dimension has its own family, Legendre (uniform) or Hermite (normal);
  * the basis is ORTHONORMAL (Legendre sqrt(2n+1) P_n, Hermite He_n / sqrt(n!)), which is what makes
    mean = c_0 and variance = sum c_a^2 (a != 0) exact; the notebook's Hermite basis (hermitenorm,
    not divided by sqrt(n!)) makes those formulas wrong for normal inputs of degree >= 2;
  * vectorised evaluation, many outputs fitted at once (one design matrix, one QR);
  * leave-one-out (LOO) error in closed form from the hat matrix, to choose the degree.

Inputs are given in standard ("germ") coordinates: uniform -> [-1, 1], normal -> N(0, 1)
(see pce_inputs.to_germ).
"""
from itertools import combinations
from math import factorial

import numpy as np


def total_degree_indices(d, p):
    """Multi-indices a (len d) with |a| <= p, sorted by total degree then lexicographically."""
    out = [()]
    for _ in range(d):
        out = [a + (k,) for a in out for k in range(p + 1) if sum(a) + k <= p]
    out.sort(key=lambda a: (sum(a), tuple(-x for x in a)))
    return np.array(out, dtype=int).reshape(-1, d)


def n_terms(d, p):
    return factorial(d + p) // (factorial(d) * factorial(p))


def poly_1d(kind, x, p):
    """Orthonormal polynomials of degree 0..p at x: array (len(x), p + 1)."""
    x = np.asarray(x, dtype=float)
    V = np.empty((x.size, p + 1))
    V[:, 0] = 1.0
    if p == 0:
        return V
    if kind == "uniform":                     # Legendre recurrence, then normalise for density 1/2 on [-1, 1]
        V[:, 1] = x
        for n in range(1, p):
            V[:, n + 1] = ((2 * n + 1) * x * V[:, n] - n * V[:, n - 1]) / (n + 1)
        V *= np.sqrt(2 * np.arange(p + 1) + 1.0)
    elif kind == "normal":                    # probabilists' Hermite recurrence, then divide by sqrt(n!)
        V[:, 1] = x
        for n in range(1, p):
            V[:, n + 1] = x * V[:, n] - n * V[:, n - 1]
        V /= np.sqrt([float(factorial(n)) for n in range(p + 1)])
    else:
        raise ValueError(f"unknown input kind {kind!r}")
    return V


class PCE:
    """y(xi) ~ sum_a c_a Psi_a(xi), Psi_a orthonormal, |a| <= p. Fits several outputs at once."""

    def __init__(self, kinds, p):
        self.kinds, self.p, self.d = list(kinds), int(p), len(kinds)
        self.alpha = total_degree_indices(self.d, self.p)
        self.P = len(self.alpha)
        self.coef = None

    # ------------------------------------------------------------- basis
    def basis(self, Xi):
        """Design matrix Psi (n, P) at germ points Xi (n, d)."""
        Xi = np.atleast_2d(Xi)
        Psi = np.ones((len(Xi), self.P))
        for j, kind in enumerate(self.kinds):
            V = poly_1d(kind, Xi[:, j], self.p)
            Psi *= V[:, self.alpha[:, j]]
        return Psi

    # ------------------------------------------------------------- fit
    def fit(self, Xi, Y, Psi=None):
        """Least-squares coefficients for outputs Y (n,) or (n, m); rows with NaN in a column are left
        out for that column. Sets coef (P, m) and loo (m,): LOO mean squared error / variance of y."""
        Y = np.asarray(Y, dtype=float)
        self._squeeze = Y.ndim == 1
        Y = Y.reshape(len(Y), -1)
        Psi = self.basis(Xi) if Psi is None else Psi
        m = Y.shape[1]
        self.coef = np.full((self.P, m), np.nan)
        self.loo = np.full(m, np.nan)
        self.n_fit = np.zeros(m, dtype=int)
        finite = np.isfinite(Y)
        # group the columns by their set of usable rows: one QR per group
        keys = {}
        for k in range(m):
            keys.setdefault(finite[:, k].tobytes(), []).append(k)
        for cols in keys.values():
            rows = finite[:, cols[0]]
            if rows.sum() < self.P + 2:
                continue
            Q, R = np.linalg.qr(Psi[rows])
            Yc = Y[np.ix_(rows, cols)]
            c = np.linalg.solve(R, Q.T @ Yc)
            h = np.einsum("ij,ij->i", Q, Q)                      # leverage (hat-matrix diagonal)
            loo_res = (Yc - Psi[rows] @ c) / np.maximum(1.0 - h, 1e-12)[:, None]
            var = Yc.var(0)
            self.coef[:, cols] = c
            self.loo[cols] = np.mean(loo_res ** 2, 0) / np.where(var > 0, var, np.nan)
            self.n_fit[cols] = rows.sum()
        return self

    def __call__(self, Xi, chunk=4000):
        Xi = np.atleast_2d(Xi)
        out = np.concatenate([self.basis(Xi[i:i + chunk]) @ self.coef for i in range(0, len(Xi), chunk)])
        return out[:, 0] if self._squeeze else out

    # ------------------------------------------------------------- moments and Sobol indices
    def mean(self):
        return self._s(self.coef[0])

    def variance(self):
        return self._s(np.sum(self.coef[1:] ** 2, 0))

    def _s(self, v):
        return v[0] if self._squeeze else v

    def partial_variance(self, mask):
        return self._s(np.sum(self.coef[mask] ** 2, 0))

    def sobol_first(self):
        """S1 (d, m): variance of terms in input i only, over the total variance."""
        act = self.alpha > 0
        V = np.sum(self.coef[1:] ** 2, 0)
        S = np.array([np.sum(self.coef[act[:, i] & (act.sum(1) == 1)] ** 2, 0) for i in range(self.d)]) / V
        return S[:, 0] if self._squeeze else S

    def sobol_total(self):
        """ST (d, m): variance of all terms containing input i, over the total variance."""
        act = self.alpha > 0
        V = np.sum(self.coef[1:] ** 2, 0)
        S = np.array([np.sum(self.coef[act[:, i]] ** 2, 0) for i in range(self.d)]) / V
        return S[:, 0] if self._squeeze else S

    def sobol_second(self):
        """{(i, j): S_ij (m,)}: variance of terms in exactly inputs i and j, over the total variance."""
        act = self.alpha > 0
        V = np.sum(self.coef[1:] ** 2, 0)
        out = {}
        for i, j in combinations(range(self.d), 2):
            mask = act[:, i] & act[:, j] & (act.sum(1) == 2)
            out[(i, j)] = self._s(np.sum(self.coef[mask] ** 2, 0) / V)
        return out


def fit_best_degree(kinds, Xi, Y, degrees, min_ratio=2.0):
    """Fit every degree with n >= min_ratio * P and keep, per output, the one with the lowest LOO error.
    Returns (dict p -> fitted PCE, best degree per output (m,), LOO error per output (m,))."""
    Y = np.asarray(Y, dtype=float).reshape(len(Y), -1)
    fits = {}
    for p in degrees:
        if len(Xi) < min_ratio * n_terms(len(kinds), p):
            continue
        fits[p] = PCE(kinds, p).fit(Xi, Y)
    if not fits:
        raise ValueError(f"{len(Xi)} points are too few for degree {min(degrees)} (need {min_ratio} x terms)")
    L = np.array([fits[p].loo for p in fits])                     # (n_degrees, m)
    L = np.where(np.isfinite(L), L, np.inf)
    ps = np.array(list(fits))
    best = ps[np.argmin(L, 0)]
    return fits, best, L.min(0)
