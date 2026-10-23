import numpy as np

from cfdedu_py.mesh.construct_conn_from_xdg import construct_conn_from_xdg
from cfdedu_py.mesh.construct_e2bnd_from_bndlbl import construct_e2bnd_from_bndlbl
from cfdedu_py.mesh.create_mesh import create_mesh
from cfdedu_py.mesh.create_node2elem_map_cart import create_node2elem_map_cart


def create_mesh_cart_with_ghost_cells(msh0):
    """Create a Cartesian mesh with ghost cells from a Cartesian mesh (without
    ghost cells). Elements are ordered such that the first N elements of msh
    agree with the first N elements of msh0; the ghost cells are elements
    msh0.nelem..msh.nelem-1. There is no guarantee on the ordering of the
    nodes (in general they will not agree between msh and msh0).

    Example
    -------
    xcart = [np.linspace(0, 1, 10), np.linspace(0, 1, 10)]
    sgndist = struct(fd=lambda p: drectangle(p, 0, 1, 0, 1), pars=None)
    msh0 = create_cart_mesh(xcart, sgndist, lambda x_: 1, True)
    msh = create_mesh_cart_with_ghost_cells(msh0)"""
    ndim = msh0.xcg.shape[0]
    nnpe, nelem0 = msh0.e2vcg.shape
    nfpe = msh0.lfcnsp.geom.f2n.shape[1]

    # Convert input mesh to DG format
    xdg0 = msh0.xcg[:, msh0.e2vcg]

    # The number of ghost cells is the number of boundary faces
    nbnd_fc = int((~np.isnan(msh0.e2bnd)).sum())
    xdg = np.zeros((ndim, nnpe, nelem0 + nbnd_fc))
    xdg[:, :, :nelem0] = xdg0

    # Populate ghost nodes
    cnt = 0
    for e in range(nelem0):
        dx = msh0.transf_data.dx[:, e]
        for f in range(nfpe):
            if not np.isnan(msh0.e2bnd[f, e]):
                # Direction and distance to offset existing element
                N = msh0.lfcnsp.geom.N[:, f]
                ds = dx[f % ndim]

                # Displace existing element to form ghost element
                xdg[:, :, nelem0 + cnt] = xdg0[:, :, e] + ds * N[:, None]
                cnt += 1

    # Connectivity from unassembled elements
    xcg, e2vcg = construct_conn_from_xdg(xdg)

    # Boundary mapping; labels irrelevant because all boundaries consist of ghost cells
    e2bnd = construct_e2bnd_from_bndlbl(lambda x_: 1, xcg, e2vcg, msh0.lfcnsp.geom.f2n)

    # Create mesh
    msh = create_mesh("hcube", xcg, e2vcg, e2bnd, msh0.sgndist)
    msh.xcart = msh0.xcart
    msh.e2vcg_per = e2vcg
    msh.n2e = create_node2elem_map_cart(xcg.shape[1], e2vcg)
    msh.nodes_nonghost = np.unique(msh.e2vcg[:, :nelem0])
    msh.nelem_nonghost = nelem0
    return msh
