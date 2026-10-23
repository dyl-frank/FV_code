from cfdedu_py.geom.eval_bndmap_master_hcube import eval_bndmap_master_hcube
from cfdedu_py.geom.eval_bndmap_master_simp import eval_bndmap_master_simp


def eval_bndmap_master(etype, ndim, r):
    """Mapping from boundary parameter to the coordinate on the face."""
    if etype.lower() == "hcube":
        return eval_bndmap_master_hcube(ndim, r)
    elif etype.lower() == "simp":
        return eval_bndmap_master_simp(ndim, r)
    raise ValueError(f"{etype} geometry not supported")
