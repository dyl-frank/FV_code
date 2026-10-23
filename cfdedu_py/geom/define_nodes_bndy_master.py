from cfdedu_py.geom.define_nodes_bndy_master_simp import define_nodes_bndy_master_simp
from cfdedu_py.geom.define_nodes_bndy_master_hcube import define_nodes_bndy_master_hcube


def define_nodes_bndy_master(etype, ndim, porder):
    """Nodal distribution, faces/edges/vertices of NDIM-dimensional element."""
    if etype.lower() == "simp":
        return define_nodes_bndy_master_simp(ndim, porder)
    elif etype.lower() == "hcube":
        return define_nodes_bndy_master_hcube(ndim, porder)
    raise ValueError("Not supported")
