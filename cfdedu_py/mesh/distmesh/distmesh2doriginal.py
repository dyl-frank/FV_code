import numpy as np
from scipy.spatial import Delaunay

from cfdedu_py.mesh.distmesh.distmesh2d import _colon


def distmesh2doriginal(fd, fh, h0, bbox, pfix, *args, rng=None):
    """Original (short) version of distmesh2d; see distmesh2d for the arguments."""
    rng = np.random.default_rng(rng)
    bbox = np.asarray(bbox, dtype=float)
    pfix = np.zeros((0, 2)) if pfix is None else np.asarray(pfix, dtype=float).reshape(-1, 2)
    dptol, ttol, Fscale, deltat = 0.001, 0.1, 1.2, 0.2
    geps = 0.001 * h0
    deps = np.sqrt(np.finfo(float).eps) * h0

    # 1. Initial distribution in bounding box (equilateral triangles)
    x, y = np.meshgrid(_colon(bbox[0, 0], h0, bbox[1, 0]),
                       _colon(bbox[0, 1], h0 * np.sqrt(3) / 2, bbox[1, 1]))
    x[1::2, :] += h0 / 2
    p = np.column_stack([x.ravel(order="F"), y.ravel(order="F")])
    # 2. Remove points outside the region, apply the rejection method
    p = p[fd(p, *args) < geps, :]
    r0 = 1.0 / fh(p, *args) ** 2
    p = np.vstack([pfix, p[rng.random(p.shape[0]) < r0 / r0.max(), :]])
    N = p.shape[0]
    pold = np.inf
    while True:
        # 3. Retriangulation by the Delaunay algorithm
        with np.errstate(invalid="ignore"):
            moved = np.max(np.sqrt(((p - pold) ** 2).sum(axis=1)) / h0) > ttol
        if moved:
            pold = p.copy()
            t = Delaunay(p).simplices
            pmid = (p[t[:, 0], :] + p[t[:, 1], :] + p[t[:, 2], :]) / 3
            t = t[fd(pmid, *args) < -geps, :]
            # 4. Describe each bar by a unique pair of nodes
            bars = np.vstack([t[:, [0, 1]], t[:, [0, 2]], t[:, [1, 2]]])
            bars = np.unique(np.sort(bars, axis=1), axis=0)
        # 6. Move mesh points based on bar lengths L and forces F
        barvec = p[bars[:, 0], :] - p[bars[:, 1], :]
        L = np.sqrt((barvec ** 2).sum(axis=1))
        hbars = fh((p[bars[:, 0], :] + p[bars[:, 1], :]) / 2, *args)
        L0 = hbars * Fscale * np.sqrt((L ** 2).sum() / (hbars ** 2).sum())
        F = np.maximum(L0 - L, 0)
        Fvec = (F / L)[:, None] * barvec
        Ftot = np.zeros((N, 2))
        np.add.at(Ftot, bars[:, 0], Fvec)
        np.add.at(Ftot, bars[:, 1], -Fvec)
        Ftot[:pfix.shape[0], :] = 0
        p = p + deltat * Ftot
        # 7. Bring outside points back to the boundary
        d = fd(p, *args)
        ix = d > 0
        dgradx = (fd(np.column_stack([p[ix, 0] + deps, p[ix, 1]]), *args) - d[ix]) / deps
        dgrady = (fd(np.column_stack([p[ix, 0], p[ix, 1] + deps]), *args) - d[ix]) / deps
        p[ix, :] = p[ix, :] - np.column_stack([d[ix] * dgradx, d[ix] * dgrady])
        # 8. Termination criterion
        interior = d < -geps
        if interior.any() and np.max(np.sqrt(((deltat * Ftot[interior, :]) ** 2).sum(axis=1)) / h0) < dptol:
            break
    return p, t
