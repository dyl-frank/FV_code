import numpy as np

from cfdedu_py.util.tensprod import tensprod_vector_from_onedim_unif


def define_nodes_bndy_master_hcube(ndim, porder):
    """Nodal distribution, faces/edges/vertices of NDIM-dimensional hypercube
    element of order PORDER. Returns (zk, f2n, d2n, v2n, N); index arrays are
    0-based."""
    # 0-dimensional case (boundary of 1D element)
    if ndim == 0:
        return (np.zeros((0, 1)), np.zeros((0, 0), dtype=int), np.zeros((0, 0), dtype=int),
                np.zeros(0, dtype=int), np.zeros((0, 0)))

    nv = 2 ** ndim
    nf = 2 * ndim
    nn = (porder + 1) ** ndim

    # Nodal distribution
    zk = tensprod_vector_from_onedim_unif(np.linspace(-1, 1, porder + 1), ndim)
    if porder == 0:
        zk = np.zeros((ndim, 1))

    # Helper array of node numbers (column-major numbering) used to extract
    # face/edge/vertex information
    M = np.arange(nn).reshape((porder + 1,) * ndim, order="F")

    # Face-to-node, first ndim faces aligned with the coordinate axes
    f2n = np.zeros(((porder + 1) ** (ndim - 1), nf), dtype=int)
    for i in range(ndim):
        idx = [slice(None)] * ndim
        idx[i] = 0
        f2n[:, i] = np.sort(np.atleast_1d(M[tuple(idx)]), axis=0).ravel(order="F")
        idx[i] = porder
        f2n[:, i + ndim] = np.sort(np.atleast_1d(M[tuple(idx)]), axis=0).ravel(order="F")

    # Edge-to-node
    if ndim == 1:
        d2n = np.array([[0], [porder]])
    else:
        M0 = tensprod_vector_from_onedim_unif([0, porder], ndim - 1).astype(int)
        cols = []
        for i in range(ndim):
            idx = [slice(None)] * ndim
            idx0 = [d for d in range(ndim) if d != i]
            for j in range(M0.shape[1]):
                for k in range(ndim - 1):
                    idx[idx0[k]] = M0[k, j]
                cols.append(np.asarray(M[tuple(idx)]).ravel(order="F"))
        d2n = np.array(cols).T

    # Vertex-to-node
    M0 = tensprod_vector_from_onedim_unif([0, porder], ndim).astype(int)
    v2n = np.array([M[tuple(M0[:, k])] for k in range(nv)])

    # Unit outward normals
    N = np.zeros((ndim, nf))
    for i in range(ndim):
        N[i, i] = -1
        N[i, i + ndim] = 1

    return zk, f2n, d2n, v2n, N
