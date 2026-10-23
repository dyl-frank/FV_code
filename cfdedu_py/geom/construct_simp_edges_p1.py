import numpy as np

from cfdedu_py.util.tensprod import tensprod_vector_from_onedim_unif


def construct_simp_edges_p1(v):
    """Edges of p=1 simplex in d-dimensions: array (2, ned) of (sorted) vertex
    pairs, in lexicographic order."""
    ed = np.sort(tensprod_vector_from_onedim_unif(v, 2), axis=0)
    ed = ed[:, ed[0, :] != ed[1, :]]
    return np.unique(ed.T, axis=0).T
