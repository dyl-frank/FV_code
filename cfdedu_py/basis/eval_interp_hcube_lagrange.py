import numpy as np

from cfdedu_py.basis.eval_interp_onedim_lagrange import eval_interp_onedim_lagrange
from cfdedu_py.util.tensprod import tensprod_scalar_from_onedim


def eval_interp_hcube_lagrange(xk0, x):
    """Interpolation functions for a hypercube from the 1D interpolation nodes
    XK0 (NV0,) (the hypercube nodes are their tensor product).

    X : (NDIM, NX) evaluation points.
    Returns Q (NV, NDIM+1, NX), NV = NV0^NDIM: Q[i, 0, j] = phi_i(X[:, j]),
    Q[i, 1+k, j] = d(phi_i)/d(x_k) (X[:, j])."""
    x = np.asarray(x, dtype=float)
    ndim, nx = x.shape
    nv0 = np.size(xk0)
    nv = nv0 ** ndim

    if ndim == 0:
        return np.ones((1, 1, nx))

    # 1D basis functions at each point (all dimensions); x(:) is column-major
    Q0_ = eval_interp_onedim_lagrange(xk0, x.ravel(order="F"))
    Q0 = Q0_[:, 0, :].reshape(nv0, ndim, nx, order="F")
    dQ0 = Q0_[:, 1, :].reshape(nv0, ndim, nx, order="F")

    # Tensor product of 1D basis functions
    Q = np.zeros((nv, ndim + 1, nx))
    for k in range(nx):
        Q0_k = [Q0[:, d, k] for d in range(ndim)]
        Q[:, 0, k] = tensprod_scalar_from_onedim(Q0_k)
        for j in range(ndim):
            dQ0_k = list(Q0_k)
            dQ0_k[j] = dQ0[:, j, k]
            Q[:, 1 + j, k] = tensprod_scalar_from_onedim(dQ0_k)
    return Q
