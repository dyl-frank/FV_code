import numpy as np

from cfdedu_py.util.tensprod import tensprod_vector_from_onedim_unif


def eval_vander_simp(porder, x):
    """NDIM-dimensional Vandermonde matrix of order PORDER for a simplex and
    its derivative (NDIM from the shape of X).

    X : (NDIM, NX) evaluation points.
    Returns V (NX, M) and dV (NX, M, NDIM), where M is the number of
    multinomials with exponent sum <= PORDER."""
    x = np.asarray(x, dtype=float)
    ndim, nx = x.shape

    # Exponents for entries of the Vandermonde matrix
    expnts = tensprod_vector_from_onedim_unif(np.arange(porder + 1), ndim)
    expnts = expnts[:, expnts.sum(axis=0) <= porder]          # (ndim, N)

    # Powers x[d, k]^e[d, i]: (ndim, N, nx)
    pw = x[:, None, :] ** expnts[:, :, None]
    V = pw.prod(axis=0)                                       # (N, nx)

    dV = np.zeros((expnts.shape[1], ndim, nx))
    for j in range(ndim):
        others = np.prod(np.delete(pw, j, axis=0), axis=0)    # (N, nx)
        s = expnts[j, :][:, None]
        dpw = s * x[j, :][None, :] ** np.maximum(s - 1, 0)
        dV[:, j, :] = np.where(s == 0, 0.0, others * dpw)

    return V.T, dV.transpose(2, 0, 1)
