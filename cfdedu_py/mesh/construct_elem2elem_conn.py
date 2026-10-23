import numpy as np


def construct_elem2elem_conn(e2vcg, f2n):
    """Element-to-element connectivity.

    Returns E2E (2, NF, NELEM), integer, 0-based: E2E[0, f, e] is the element
    adjacent to face f of element e and E2E[1, f, e] the face of that element
    adjacent to face f of element e. Entries are -1 (NaN in the MATLAB version)
    for faces on the boundary."""
    nelem = e2vcg.shape[1]
    nvf, nf = f2n.shape

    # Occurrences (element, local face) of each global face, in the order
    # of the linear index f + nf*e
    faces = {}
    for e in range(nelem):
        for f in range(nf):
            faces.setdefault(tuple(sorted(e2vcg[f2n[:, f], e].tolist())), []).append((e, f))

    # Connect first and last occurrence of each global face (equal for boundary)
    e2e = -np.ones((2, nf, nelem), dtype=int)
    for occ in faces.values():
        (e1, f1), (e2, f2) = occ[0], occ[-1]
        if e1 == e2:
            continue                              # boundary face
        e2e[:, f1, e1] = (e2, f2)
        e2e[:, f2, e2] = (e1, f1)
    return e2e
