from collections import Counter

import numpy as np


def construct_e2bnd_from_bndlbl(bndlbl_fcn, xcg, e2vcg, f2n):
    """Label boundaries.

    BNDLBL_FCN : function (x_) accepting the nodes (NDIM, NNPF) on a boundary
      face and returning the boundary label.
    Returns E2BND (NF, NELEM): label of each boundary face, NaN for interior faces."""
    nelem = e2vcg.shape[1]
    nvpf, nf = f2n.shape

    # Count occurrences of each (sorted) face; faces shared by two elements
    # are interior
    key = lambda idx: tuple(sorted(idx.tolist()))
    count = Counter(key(e2vcg[f2n[:, f], e]) for e in range(nelem) for f in range(nf))

    # Call the bndlbl function for boundary faces only
    e2bnd = np.full((nf, nelem), np.nan)
    for e in range(nelem):
        for f in range(nf):
            idx = e2vcg[f2n[:, f], e]
            if count[key(idx)] > 1:
                continue
            e2bnd[f, e] = bndlbl_fcn(xcg[:, idx])
    return e2bnd
