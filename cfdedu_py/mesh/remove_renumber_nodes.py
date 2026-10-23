import numpy as np


def remove_renumber_nodes(xcg0, e2vcg0):
    """Remove unused nodes and renumber so the node numbers are contiguous."""
    I, J = np.unique(e2vcg0.ravel(), return_inverse=True)
    e2vcg = J.reshape(e2vcg0.shape)
    xcg = xcg0[:, I]
    return xcg, e2vcg
