import warnings
from math import factorial

import numpy as np

from cfdedu_py.basis.create_polysp_nodal import create_polysp_nodal
from cfdedu_py.geom.get_porder_from_nnpe import get_porder_from_nnpe
from cfdedu_py.mesh.compute_transf_quant_ndim import compute_transf_quant_ndim
from cfdedu_py.mesh.construct_elem2elem_conn import construct_elem2elem_conn
from cfdedu_py.util.struct import struct


def create_mesh(etype, xcg, e2vcg, e2bnd=None, sgndist=None, e2vcg_per=None):
    """Create mesh structure from the element type, nodes, connectivity, and
    boundary information (see notation.md). E2VCG_PER is the periodic version
    of E2VCG. Index arrays are 0-based."""
    ndim = xcg.shape[0]
    nnpe, nelem = e2vcg.shape

    # Polynomial order from number of nodes per element, and geometry
    porder = get_porder_from_nnpe(etype, ndim, nnpe)
    lfcnsp = create_polysp_nodal(etype, ndim, porder)
    nf = lfcnsp.geom.f2n.shape[1]

    # Default arguments
    if e2bnd is None or np.size(e2bnd) == 0:
        e2bnd = np.full((nf, nelem), np.nan)
    if e2vcg_per is None:
        e2vcg_per = e2vcg

    # Element-to-element connectivity
    e2e = construct_elem2elem_conn(e2vcg_per, lfcnsp.geom.f2n)

    # One-point (second-order) quadrature rule
    zq = lfcnsp.geom.zk.mean(axis=1, keepdims=True)
    rq = lfcnsp.geom.rk.mean(axis=1, keepdims=True)
    if etype.lower() == "hcube":
        wq, wqf = 2.0 ** ndim, 2.0 ** (ndim - 1)
    elif etype.lower() == "simp":
        wq = abs(np.linalg.det(np.vstack([lfcnsp.geom.zk, np.ones((1, ndim + 1))]))) / factorial(ndim)
        wqf = abs(np.linalg.det(np.vstack([lfcnsp.geom.rk, np.ones((1, ndim))]))) / factorial(ndim - 1)
    else:
        raise ValueError("Element not supported")
    qrule = struct(wq=wq, zq=zq, wqf=wqf, rq=rq)

    # Transformation information
    Qv = lfcnsp.eval_basis_vol(qrule.zq)                    # (nnpe, ndim+1, 1)
    Qvf = lfcnsp.eval_basis_face(qrule.rq)                  # (nnpe, ndim+1, 1, nf)
    r2z = lfcnsp.geom.eval_bndmap(qrule.rq)

    xc = np.zeros((ndim, nelem))
    xcf = np.zeros((ndim, nf, nelem))
    dx = np.zeros((ndim, nelem))
    Nf = np.zeros((ndim, nf, nelem))
    ve = np.zeros(nelem)
    vf = np.zeros((nf, nelem))
    Tv = np.zeros((nnpe, ndim + 1, nelem))
    Tvf = np.zeros((nnpe, ndim + 1, nf, nelem))
    for e in range(nelem):
        xe = xcg[:, e2vcg[:, e]]
        dx[:, e] = xe.max(axis=1) - xe.min(axis=1)
        xq, _, detG, Gi, xqf, sigf, _, Gif, Nf_ = compute_transf_quant_ndim(
            xe, Qv, Qvf, r2z, lfcnsp.geom.N)
        xc[:, e] = xq[:, 0]
        ve[e] = detG[0]
        xcf[:, :, e] = xqf[:, 0, :]
        vf[:, e] = sigf[0, :]
        Nf[:, :, e] = Nf_[:, 0, :]
        Tv[:, 0, e] = Qv[:, 0, 0]
        Tv[:, 1:, e] = Qv[:, 1:, 0] @ Gi[:, :, 0]
        for f in range(nf):
            Tvf[:, 0, f, e] = Qvf[:, 0, 0, f]
            Tvf[:, 1:, f, e] = Qvf[:, 1:, 0, f] @ Gif[:, :, 0, f]
    ve = ve * qrule.wq
    vf = vf * qrule.wqf

    # For simplices, the bounding-box extent (dx above) overestimates the length
    # scale that enters the CFL condition; use the inradius-type length
    # 2|K|/|dK| instead (equals the inradius for a triangle and dx/2 for a square).
    # Only the time step estimates use dx for simplex meshes; the Cartesian
    # reconstruction/ghost-cell code (which needs the true cell widths) is unaffected.
    if etype.lower() == "simp":
        dx = np.tile(2 * ve / vf.sum(axis=0), (ndim, 1))
    transf_data = struct(xc=xc, xcf=xcf, Nf=Nf, ve=ve, vf=vf, dx=dx, Tv=Tv, Tvf=Tvf)

    msh = struct(ndim=ndim, porder=porder, etype=etype, xcg=xcg, e2vcg=e2vcg,
                 e2bnd=e2bnd, e2e=e2e, lfcnsp=lfcnsp, sgndist=sgndist,
                 transf_data=transf_data)

    # Check if conforming
    A = ~np.isnan(msh.e2bnd) | (msh.e2e[0] >= 0)
    if not A.all():
        warnings.warn("Resulting mesh is not conforming")

    return msh
