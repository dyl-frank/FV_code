from itertools import combinations

import numpy as np
from scipy.spatial import Delaunay


def distmeshnd(fdist, fh, h, box, fix=None, *args, rng=None):
    """N-D mesh generator using distance functions.

    p, t = distmeshnd(fdist, fh, h, box, fix, *fdistparams)

      p    : Node positions (N, NDIM)
      t    : Simplex indices (NT, NDIM+1), 0-based
      fdist: Distance function
      fh   : Edge length function
      h    : Smallest edge length
      box  : Bounding box [[xmin, ymin, ...], [xmax, ymax, ...]] (2, NDIM)
      fix  : Fixed node positions (NFIX, NDIM)
    """
    rng = np.random.default_rng(rng)
    box = np.asarray(box, dtype=float)
    dim = box.shape[1]
    fix = np.zeros((0, dim)) if fix is None or np.size(fix) == 0 else np.asarray(fix, dtype=float)
    ptol, ttol = 0.001, 0.1
    L0mult = 1 + 0.4 / 2 ** (dim - 1)
    deltat = 0.1
    geps = 1e-1 * h
    deps = np.sqrt(np.finfo(float).eps) * h

    # 1. Initial distribution in bounding box
    cbox = [np.arange(box[0, i], box[1, i] + 1e-10 * h, h) for i in range(dim)]
    pp = np.meshgrid(*cbox, indexing="ij")
    p = np.column_stack([q.ravel(order="F") for q in pp])

    # 2. Remove points outside the region, apply the rejection method
    p = p[fdist(p, *args) < geps, :]
    r0 = fh(p)
    p = np.vstack([fix, p[rng.random(p.shape[0]) < r0.min() ** dim / r0 ** dim, :]])
    N = p.shape[0]

    p0 = np.inf
    localpairs = list(combinations(range(dim + 1), 2))
    while True:
        # 3. Retriangulation by Delaunay
        with np.errstate(invalid="ignore"):
            moved = np.max(np.sqrt(((p - p0) ** 2).sum(axis=1))) > ttol * h
        if moved:
            p0 = p.copy()
            t = Delaunay(p).simplices
            pmid = sum(p[t[:, i], :] for i in range(dim + 1)) / (dim + 1)
            t = t[fdist(pmid, *args) < -geps, :]
            # 4. Describe each edge by a unique pair of nodes
            pair = np.vstack([t[:, list(lp)] for lp in localpairs])
            pair = np.unique(np.sort(pair, axis=1), axis=0)
        # 6. Move mesh points based on edge lengths L and forces F
        bars = p[pair[:, 0], :] - p[pair[:, 1], :]
        L = np.sqrt((bars ** 2).sum(axis=1))
        L0 = fh((p[pair[:, 0], :] + p[pair[:, 1], :]) / 2)
        L0 = L0 * L0mult * ((L ** dim).sum() / (L0 ** dim).sum()) ** (1 / dim)
        F = np.maximum(L0 - L, 0)
        Fbar = (F / L)[:, None] * bars
        dp = np.zeros((N, dim))
        np.add.at(dp, pair[:, 0], Fbar)
        np.add.at(dp, pair[:, 1], -Fbar)
        dp[:fix.shape[0], :] = 0
        p = p + deltat * dp
        # 7. Bring outside points back to the boundary
        d = fdist(p, *args)
        ix = d > 0
        gradd = np.zeros((ix.sum(), dim))
        for ii in range(dim):
            a = np.zeros(dim)
            a[ii] = deps
            gradd[:, ii] = (fdist(p[ix, :] + a, *args) - d[ix]) / deps
        p[ix, :] = p[ix, :] - d[ix][:, None] * gradd
        # 8. Termination criterion
        interior = d < -geps
        maxdp = np.max(deltat * np.sqrt((dp[interior, :] ** 2).sum(axis=1))) if interior.any() else np.inf
        if maxdp < ptol * h:
            break
    return p, t
