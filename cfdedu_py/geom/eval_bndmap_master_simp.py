import numpy as np

from cfdedu_py.geom.define_nodes_bndy_master_simp import define_nodes_bndy_master_simp
from cfdedu_py.basis.eval_interp_simp_lagrange import eval_interp_simp_lagrange


def eval_bndmap_master_simp(ndim, r):
    """Mapping from boundary parameter R (ndim-1, nr) to the coordinate on the
    face for the master simplex. Returns R2Z (ndim, ndim, nr, nf)."""
    nr = r.shape[1]

    # Nodes/face-to-node and nodal basis for p=1 element
    zk_p1, f2n_p1 = define_nodes_bndy_master_simp(ndim, 1)[:2]
    rk_p1 = define_nodes_bndy_master_simp(ndim - 1, 1)[0]
    Qf = eval_interp_simp_lagrange(rk_p1, r)
    Qf = Qf.reshape(Qf.shape[0], ndim * nr, order="F")

    # Mapping from face parametrized domain (ndim-1) to actual domain (ndim)
    nf = f2n_p1.shape[1]
    r2z = np.zeros((ndim, ndim, nr, nf))
    for f in range(nf):
        r2z[:, :, :, f] = (zk_p1[:, f2n_p1[:, f]] @ Qf).reshape(ndim, ndim, nr, order="F")
    return r2z
