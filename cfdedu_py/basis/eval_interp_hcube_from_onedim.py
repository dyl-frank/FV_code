import numpy as np

from cfdedu_py.util.tensprod import (tensprod_scalar_from_onedim,
                                     tensprod_scalar_from_onedim_unif)


def eval_interp_hcube_from_onedim(ndim, Q1d):
    """Interpolation functions for a hypercube from the 1D interpolation
    functions Q1d (NV, 2, NX). The nodes of the interpolation functions (and
    the points at which they are evaluated) are inherited from the tensor
    product structure.

    Returns Q (NV^NDIM, NDIM+1, NX^NDIM)."""
    dQ1d = Q1d[:, 1, :]
    Q1d = Q1d[:, 0, :]
    nv, nx = Q1d.shape

    # ndim == 0 is a special case, assuming nv = nx = 1
    if ndim == 0:
        return np.ones((1, 1, 1))

    # Permutation: basis fcns first, eval points last
    sz = []
    for _ in range(ndim):
        sz += [nv, nx]
    perm = [2 * i for i in range(ndim)] + [2 * i + 1 for i in range(ndim)]

    def reorder(v):
        return (v.reshape(sz, order="F").transpose(perm)
                 .reshape(nv ** ndim, nx ** ndim, order="F"))

    Q = np.zeros((nv ** ndim, ndim + 1, nx ** ndim))
    Q[:, 0, :] = reorder(tensprod_scalar_from_onedim_unif(Q1d.ravel(order="F"), ndim))
    for k in range(ndim):
        v = [Q1d.ravel(order="F")] * ndim
        v[k] = dQ1d.ravel(order="F")
        Q[:, 1 + k, :] = reorder(tensprod_scalar_from_onedim(v))
    return Q
