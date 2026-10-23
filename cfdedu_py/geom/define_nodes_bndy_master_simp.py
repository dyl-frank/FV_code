import numpy as np

from cfdedu_py.util.tensprod import tensprod_vector_from_onedim_unif
from cfdedu_py.geom.construct_simp_edges_p1 import construct_simp_edges_p1


def define_nodes_bndy_master_simp(ndim, porder):
    """Nodal distribution, faces/edges/vertices of NDIM-dimensional simplex
    element of order PORDER. Returns (zk, f2n, d2n, v2n, N); index arrays are
    0-based."""
    # 0-dimensional case (boundary of 1D element)
    if ndim == 0:
        return (np.zeros((0, 1)), np.zeros((0, 0), dtype=int), np.zeros((0, 0), dtype=int),
                np.zeros(0, dtype=int), np.zeros((0, 0)))

    nf = ndim + 1
    nd = ndim * (ndim + 1) // 2
    nv = ndim + 1

    # Nodal distribution
    zk = tensprod_vector_from_onedim_unif(np.linspace(0, 1, porder + 1), ndim)
    zk = zk[:, zk.sum(axis=0) <= 1.0 + 1e-12]
    if porder == 0:
        zk = 0.5 * np.ones((ndim, 1))

    # Helper array of node numbers (-1 where there is no node) that assists
    # in extracting face information. Nodes are numbered in column-major order
    # of the multi-index (e.g., the order of ZK).
    shp = (porder + 1,) * ndim
    subs = np.array(np.unravel_index(np.arange((porder + 1) ** ndim), shp, order="F"))
    ssum = subs.sum(axis=0)
    mflat = -np.ones(subs.shape[1], dtype=int)
    keep = ssum <= porder
    mflat[keep] = np.arange(keep.sum())
    M = mflat.reshape(shp, order="F")
    nn_dm1 = int((ssum == porder).sum())

    # Face-to-node, first ndim faces (aligned with coordinate axes)
    f2n = np.zeros((nn_dm1, nf), dtype=int)
    for i in range(ndim):
        idx = [slice(None)] * ndim
        idx[i] = 0
        S = np.atleast_1d(np.squeeze(M[tuple(idx)])).astype(float)
        S[S < 0] = np.inf  # missing nodes sort to the end (NaN in MATLAB)
        S = np.sort(S, axis=0).ravel(order="F")
        f2n[:, i] = S[np.isfinite(S)].astype(int)

    # Face-to-node, inclined face
    f2n[:, -1] = mflat[ssum == porder]

    # Vertex-to-node
    M0 = tensprod_vector_from_onedim_unif([0, porder], ndim).astype(int)
    M0 = M0[:, M0.sum(axis=0) <= porder]
    v2n = np.array([M[tuple(M0[:, k])] for k in range(nv)])

    # Edge-to-node
    ed0 = v2n[construct_simp_edges_p1(np.arange(nv))]
    d2n = np.full((porder + 1, nd), -1, dtype=int)
    for k in range(nd):
        zk0 = zk[:, ed0[0, k]]
        zk1 = zk[:, ed0[1, k]]
        v = zk1 - zk0
        v = v / np.linalg.norm(v)
        dz = zk - zk0[:, None]
        dz_nrm = np.sqrt((dz ** 2).sum(axis=0))
        with np.errstate(invalid="ignore", divide="ignore"):
            cth = (v @ dz) / dz_nrm
            idx = np.flatnonzero((dz_nrm < 1e-8) | (np.abs(cth - 1) < 1e-8))
        d2n[:, k] = idx

    # Unit outward normals
    N = np.zeros((ndim, nf))
    for i in range(ndim):
        N[i, i] = -1
    N[:, -1] = 1 / np.sqrt(ndim)

    return zk, f2n, d2n, v2n, N
