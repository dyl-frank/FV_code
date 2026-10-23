import warnings

import numpy as np

from cfdedu_py.basis.create_polysp_nodal import create_polysp_nodal
from cfdedu_py.mesh.construct_conn_from_xdg import construct_conn_from_xdg
from cfdedu_py.mesh.construct_e2bnd_from_bndlbl import construct_e2bnd_from_bndlbl
from cfdedu_py.mesh.create_mesh import create_mesh
from cfdedu_py.mesh.create_node2elem_map_cart import create_node2elem_map_cart
from cfdedu_py.mesh.remove_renumber_nodes import remove_renumber_nodes


def create_cart_mesh(xcart, sgndist, bndlbl_fcn, is_periodic=False):
    """Create Cartesian mesh.

    XCART : list (ndim,) : XCART[i] contains the nodal coordinates in direction i
    SGNDIST : struct with ``fd`` : function of points (N, NDIM) returning the
      signed distance; elements with centroid at d >= 0 are removed
    BNDLBL_FCN : function (x_) accepting the nodes on a boundary face and
      returning the boundary label
    IS_PERIODIC : bool : Whether to make mesh/domain periodic"""
    ndim = len(xcart)
    nn_per_dim = np.array([len(v_) for v_ in xcart])
    nel_per_dim = nn_per_dim - 1
    nelem = int(np.prod(nel_per_dim))
    lfcnsp = create_polysp_nodal("hcube", ndim, 1)
    periodic_dims = list(range(ndim)) if is_periodic else []

    # Nodal coordinates (first dimension varies fastest)
    X = np.meshgrid(*xcart, indexing="ij")
    xcg = np.array([x.ravel(order="F") for x in X])

    # Node numbers of each element
    M = np.arange(int(np.prod(nn_per_dim))).reshape(nn_per_dim, order="F")
    strt = M[tuple(slice(0, n) for n in nel_per_dim)].ravel(order="F")
    off = M[(slice(0, 2),) * ndim].ravel(order="F")
    e2vcg = strt[None, :] + off[:, None]

    # Nodal coordinates in elementwise form
    xdg = xcg[:, e2vcg]

    # Remove elements based on signed distance function
    xdg_cntr = xdg.mean(axis=1)
    el2keep = np.asarray(sgndist.fd(xdg_cntr.T)).ravel() < 0
    xdg = xdg[:, :, el2keep]

    # Create connectivity
    xcg, e2vcg = construct_conn_from_xdg(xdg)

    # Adjust connectivity if periodic
    xcg_per, e2vcg_per = xcg, e2vcg
    if len(periodic_dims) > 0:
        e2vcg_per = e2vcg.copy()
        lims = np.column_stack([xcg.min(axis=1), xcg.max(axis=1)])
        for d in periodic_dims:
            idx_dim = [k for k in range(ndim) if k != d]
            idx_bnd_min = np.flatnonzero(xcg[d, :] == lims[d, 0])
            idx_bnd_max = np.flatnonzero(xcg[d, :] == lims[d, 1])
            for nd_max in idx_bnd_max:
                dx = xcg[np.ix_(idx_dim, idx_bnd_min)] - xcg[idx_dim, nd_max][:, None]
                nd_min = idx_bnd_min[np.all(np.abs(dx) < 1e-14, axis=0)]
                if nd_min.size > 0:
                    e2vcg_per[e2vcg_per == nd_max] = nd_min[0]
        xcg_per, e2vcg_per = remove_renumber_nodes(xcg_per, e2vcg_per)

    # Element boundary labels
    e2bnd = construct_e2bnd_from_bndlbl(bndlbl_fcn, xcg_per, e2vcg_per, lfcnsp.geom.f2n)

    # Create mesh
    msh = create_mesh("hcube", xcg, e2vcg, e2bnd, sgndist, e2vcg_per)
    msh.xcart = xcart
    msh.e2vcg_per = e2vcg_per
    msh.n2e = create_node2elem_map_cart(xcg.shape[1], e2vcg_per)
    msh.nodes_nonghost = np.arange(xcg.shape[1])
    msh.nelem_nonghost = e2vcg.shape[1]

    # Check if conforming
    A = ~np.isnan(msh.e2bnd) | (msh.e2e[0] >= 0)
    if not A.all():
        warnings.warn("Resulting mesh is not conforming")

    return msh
