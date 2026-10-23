import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def construct_conn_from_xdg(xdg, tol=1e-12):
    """Create mesh (XCG, E2VCG) from the nodes associated with each element
    (no connectivity information).

    XDG : (NDIM, NNODE_PER_ELEM, NELEM) nodal coordinates of each element.
    Nodes are merged if all coordinates agree within TOL*max(abs(XDG)) (as in
    MATLAB's uniquetol) and the unique nodes are sorted lexicographically."""
    ndim, nvpe, nelem = xdg.shape

    X = xdg.reshape(ndim, nvpe * nelem, order="F").T
    n = X.shape[0]
    scale = np.abs(X).max() if X.size else 1.0
    tol_abs = tol * (scale if scale > 0 else 1.0)

    # Group points that agree within the tolerance (all coordinates)
    pairs = cKDTree(X).query_pairs(tol_abs, p=np.inf, output_type="ndarray")
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    ngrp, lab = connected_components(A, directed=False)

    # Representative of each group: its lexicographically smallest point
    order = np.lexsort(X.T[::-1])                  # sort by col 0, then 1, ...
    first = np.full(ngrp, -1)
    for i in order[::-1]:
        first[lab[i]] = i
    reps = X[first, :]

    # Number groups in lexicographic order of their representatives
    rank = np.empty(ngrp, dtype=int)
    rank[np.lexsort(reps.T[::-1])] = np.arange(ngrp)
    I = rank[lab]

    xcg = reps[np.argsort(rank), :].T
    e2vcg = I.reshape(nvpe, nelem, order="F")
    return xcg, e2vcg
