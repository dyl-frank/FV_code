import numpy as np

from cfdedu_py.basis.eval_vander_simp import eval_vander_simp
from cfdedu_py.geom.get_porder_from_nnpe import get_porder_from_nnpe


def eval_interp_simp_lagrange(xk, x):
    """Interpolation functions for a simplex using Lagrange polynomials (NDIM
    and the polynomial degree are determined from the nodes XK (NDIM, NV)).

    X : (NDIM, NX) evaluation points.
    Returns Q (NV, NDIM+1, NX): Q[i, 0, j] = phi_i(X[:, j]),
    Q[i, 1+k, j] = d(phi_i)/d(x_k) (X[:, j])."""
    xk = np.asarray(xk, dtype=float)
    x = np.asarray(x, dtype=float)
    ndim, nv = xk.shape
    nx = x.shape[1]

    # ndim == 0 is a special case, assuming nv = nx = 1
    if ndim == 0:
        return np.ones((1, 1, 1))

    # nv == 1 (porder == 0)
    if nv == 1:
        Q = np.zeros((nv, ndim + 1, nx))
        Q[:, 0, :] = 1
        return Q

    porder = get_porder_from_nnpe("simp", ndim, nv)

    # Vandermonde matrix at element nodes and evaluation points
    Vh, _ = eval_vander_simp(porder, xk)
    Vt, dVt = eval_vander_simp(porder, x)

    Q = np.zeros((nv, ndim + 1, nx))
    Q[:, 0, :] = np.linalg.solve(Vh.T, Vt.T)
    for j in range(ndim):
        Q[:, 1 + j, :] = np.linalg.solve(Vh.T, dVt[:, :, j].T)
    return Q
