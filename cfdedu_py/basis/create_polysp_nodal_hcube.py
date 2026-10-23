import numpy as np

from cfdedu_py.util.create_master_geom import create_master_geom
from cfdedu_py.util.struct import struct
from cfdedu_py.basis.eval_interp_hcube_lagrange import eval_interp_hcube_lagrange
from cfdedu_py.geom.eval_bndmap_master_hcube import eval_bndmap_master_hcube


def create_polysp_nodal_hcube(ndim, porder, z=None, r=None):
    """Local function space (Qk) over the master hypercube element.

    Z : (NDIM, NPT) points in the master domain at which to evaluate the basis
      (defaults to ZK). R : (NDIM-1, NPT_FC) points on the master boundary at
      which to evaluate the boundary parametrization (defaults to RK).
    Returns LFCNSP (see notation.md)."""
    geom = create_master_geom("hcube", ndim, porder)
    zk = geom.zk
    zk0 = np.unique(zk[0, :])
    nn = zk.shape[1]
    nf = geom.f2n.shape[1]

    if z is None or np.size(z) == 0:
        z = zk
    if r is None or np.size(r) == 0:
        r = geom.rk
    nr = r.shape[1]

    # Basis functions, volume
    Qv = eval_interp_hcube_lagrange(zk0, z)

    # Mapping from face parametrized domain (ndim-1) to actual domain (ndim)
    r2z = geom.eval_bndmap(r)

    # Basis functions, faces
    Qvf = np.zeros((nn, ndim + 1, nr, nf))
    for f in range(nf):
        Qvf[:, :, :, f] = eval_interp_hcube_lagrange(zk0, r2z[:, 0, :, f])

    return struct(desc="Q", geom=geom, z=z, r=r, r2z=r2z, Qv=Qv, Qvf=Qvf,
                  eval_basis_vol=lambda z_: eval_interp_hcube_lagrange(zk0, z_),
                  eval_basis_face=lambda r_: _eval_interp_hcube_lagrange_bnd(zk0, r_))


def _eval_interp_hcube_lagrange_bnd(zk0, r):
    """Face basis functions at the face parameter points R."""
    ndimm1, nr = r.shape
    ndim = ndimm1 + 1
    r2z = eval_bndmap_master_hcube(ndim, r)
    nf = r2z.shape[3]
    nnpe = np.size(zk0) ** ndim

    Qvf = np.zeros((nnpe, ndim + 1, nr, nf))
    for f in range(nf):
        Qvf[:, :, :, f] = eval_interp_hcube_lagrange(zk0, r2z[:, 0, :, f])
    return Qvf
