from cfdedu_py.basis.create_polysp_nodal_simp import create_polysp_nodal_simp
from cfdedu_py.basis.create_polysp_nodal_hcube import create_polysp_nodal_hcube


def create_polysp_nodal(etype, ndim, porder, z=None, r=None):
    """Local function space over the master element (see notation.md, LFCNSP)."""
    if etype.lower() == "simp":
        return create_polysp_nodal_simp(ndim, porder, z, r)
    elif etype.lower() == "hcube":
        return create_polysp_nodal_hcube(ndim, porder, z, r)
    raise ValueError("Not supported")
