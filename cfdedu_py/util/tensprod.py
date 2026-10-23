"""Tensor products of 1D arrays (first index varies fastest, as in MATLAB's ndgrid)."""
import numpy as np


def tensprod_scalar_from_onedim(vk):
    """v = vk[0] x ... x vk[-1], i.e., v[i, j, ...] = vk[0][i]*vk[1][j]*...,
    returned flattened in column-major order (first index fastest)."""
    v = np.asarray(vk[0], dtype=float).ravel(order="F")
    for vk_ in vk[1:]:
        v = np.outer(v, np.asarray(vk_, dtype=float).ravel(order="F")).ravel(order="F")
    return v


def tensprod_scalar_from_onedim_unif(v1, N):
    """Scalar tensor product of a vector with itself N times."""
    return tensprod_scalar_from_onedim([v1] * N)


def tensprod_vector_from_onedim(vk):
    """Vector tensor product: v[:, i, j, ...] = (vk[0][i], vk[1][j], ...).

    Returns an array of shape (N, prod(len(vk[k]))), column-major ordering."""
    out = np.meshgrid(*[np.asarray(v).ravel() for v in vk], indexing="ij")
    return np.array([M.ravel(order="F") for M in out])


def tensprod_vector_from_onedim_unif(v1, N):
    """Vector tensor product of a vector with itself N times."""
    return tensprod_vector_from_onedim([v1] * N)
