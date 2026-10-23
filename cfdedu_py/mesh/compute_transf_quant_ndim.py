import numpy as np


def compute_transf_quant_ndim(xe, Qv, Qvf, r2z, N0):
    """Transformation quantities for a single element given its nodal
    coordinates in physical space XE (NDIM, NVPE) and basis functions (and
    derivatives) Qv, Qvf, r2z, N0 (see notation.md).

    Returns (xq, G, detG, Gi, xqf, sigf, Gf, Gif, Nf)."""
    ndim = xe.shape[0]
    nf = N0.shape[1]
    nx = Qv.shape[2]
    nxf = Qvf.shape[2]

    # Volume terms
    A = np.einsum("dv,vjk->djk", xe, Qv)                    # (ndim, ndim+1, nx)
    xq = A[:, 0, :]
    G = A[:, 1:, :]
    Gt = np.moveaxis(G, 2, 0)                               # (nx, ndim, ndim)
    detG = np.linalg.det(Gt)
    Gi = np.moveaxis(np.linalg.inv(Gt), 0, 2)

    # Face terms
    A = np.einsum("dv,vjkf->djkf", xe, Qvf)                 # (ndim, ndim+1, nxf, nf)
    xqf = A[:, 0, :, :]
    Gf = A[:, 1:, :, :]
    Gft = np.moveaxis(Gf, (0, 1), (2, 3))                   # (nxf, nf, ndim, ndim)
    detGf = np.linalg.det(Gft)
    Gift = np.linalg.inv(Gft)
    Gif = np.moveaxis(Gift, (2, 3), (0, 1))

    # Outward normals: n = det(Gf) Gf^{-T} N0
    n_ = detGf[..., None] * np.einsum("kfji,jf->kfi", Gift, N0)
    Nf = np.moveaxis(n_ / np.linalg.norm(n_, axis=-1, keepdims=True), 2, 0)

    # Face scaling
    if ndim == 1:
        sigf = np.ones((nxf, nf))
    else:
        Rt = np.moveaxis(r2z[:, 1:, :, :], (0, 1), (2, 3))  # (nxf, nf, ndim, ndim-1)
        Ff = Gft @ Rt
        sigf = np.sqrt(np.linalg.det(np.swapaxes(Ff, -1, -2) @ Ff))

    return xq, G, detG, Gi, xqf, sigf, Gf, Gif, Nf
