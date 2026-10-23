from cfdedu_py.geom.define_nodes_bndy_master_simp import define_nodes_bndy_master_simp
from cfdedu_py.geom.define_nodes_bndy_master_hcube import define_nodes_bndy_master_hcube
from cfdedu_py.geom.eval_bndmap_master_simp import eval_bndmap_master_simp
from cfdedu_py.geom.eval_bndmap_master_hcube import eval_bndmap_master_hcube
from cfdedu_py.util.struct import struct


def create_master_geom(etype, ndim, porder):
    """Create nodal distribution, faces/edges/vertices of NDIM-dimensional
    element of type ETYPE of order PORDER (see notation.md, GEOM)."""
    if etype.lower() == "simp":
        rk = define_nodes_bndy_master_simp(ndim - 1, porder)[0]
        zk, f2n, d2n, v2n, N = define_nodes_bndy_master_simp(ndim, porder)
        eval_bndmap = lambda r_: eval_bndmap_master_simp(ndim, r_)
    elif etype.lower() == "hcube":
        rk = define_nodes_bndy_master_hcube(ndim - 1, porder)[0]
        zk, f2n, d2n, v2n, N = define_nodes_bndy_master_hcube(ndim, porder)
        eval_bndmap = lambda r_: eval_bndmap_master_hcube(ndim, r_)
    else:
        raise ValueError("Not supported")

    return struct(etype=etype, porder=porder, rk=rk, zk=zk, f2n=f2n, d2n=d2n,
                  v2n=v2n, N=N, eval_bndmap=eval_bndmap)
