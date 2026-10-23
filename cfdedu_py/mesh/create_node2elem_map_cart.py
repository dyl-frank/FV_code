import numpy as np


def create_node2elem_map_cart(nnode, e2vcg):
    """Node-to-element mapping for a Cartesian mesh. Returns N2E (2^NDIM, NNODE),
    0-based, with -1 (NaN in MATLAB) where there is no element.

    Note: nnode is not necessarily equal to max(e2vcg)+1 (e.g., periodic)."""
    nvpe, nelem = e2vcg.shape
    ndim = int(round(np.log(nvpe) / np.log(2)))

    # Mapping from local node number to local element number
    n2e_loc = np.arange(nvpe)[::-1]               # checked geometrically for ndim=1,2,3

    n2e = -np.ones((2 ** ndim, nnode), dtype=int)
    for k in range(nvpe):
        n2e[n2e_loc[k], e2vcg[k, :]] = np.arange(nelem)
    return n2e
