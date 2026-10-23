import numpy as np
from scipy.spatial import Delaunay

from cfdedu_py.mesh.distmesh.mesh_utils import fixmesh


def _colon(a, step, b):
    """MATLAB a:step:b."""
    n = int(np.floor((b - a) / step + 1e-10)) + 1
    return a + step * np.arange(n)


def distmesh2d(fd, fh, h0, bbox, pfix=None, maxit=np.inf, *args, rng=None, plot=False):
    """2-D mesh generator using distance functions.

    p, t = distmesh2d(fd, fh, h0, bbox, pfix, maxit, *fparams)

      p      : Node positions (N, 2)
      t      : Triangle indices (NT, 3), 0-based
      fd     : Distance function d(p), p of shape (N, 2)
      fh     : Scaled edge length function h(p)
      h0     : Initial edge length
      bbox   : Bounding box [[xmin, ymin], [xmax, ymax]]
      pfix   : Fixed node positions (NFIX, 2)
      fparams: Additional parameters passed to fd and fh
      rng    : numpy Generator (or seed) for the rejection method
      plot   : Whether to plot the mesh at each retriangulation
    """
    rng = np.random.default_rng(rng)
    bbox = np.asarray(bbox, dtype=float)
    pfix = np.zeros((0, 2)) if pfix is None else np.asarray(pfix, dtype=float).reshape(-1, 2)
    dptol, ttol, Fscale, deltat = 0.001, 0.1, 1.2, 0.2
    geps = 0.001 * h0
    deps = np.sqrt(np.finfo(float).eps) * h0
    densityctrlfreq = 30

    # 1. Initial distribution in bounding box (equilateral triangles)
    x, y = np.meshgrid(_colon(bbox[0, 0], h0, bbox[1, 0]),
                       _colon(bbox[0, 1], h0 * np.sqrt(3) / 2, bbox[1, 1]))
    x[1::2, :] += h0 / 2                                   # Shift even rows
    p = np.column_stack([x.ravel(order="F"), y.ravel(order="F")])

    # 2. Remove points outside the region, apply the rejection method
    p = p[fd(p, *args) < geps, :]
    r0 = 1.0 / fh(p, *args) ** 2
    p = p[rng.random(p.shape[0]) < r0 / r0.max(), :]
    if pfix.shape[0] > 0:                                  # Remove duplicated nodes
        p = np.unique(p, axis=0)
        p = p[~(p[:, None, :] == pfix[None, :, :]).all(axis=2).any(axis=1), :]
    pfix = np.unique(pfix, axis=0)
    nfix = pfix.shape[0]
    p = np.vstack([pfix, p])                               # Prepend fix points
    N = p.shape[0]

    count = 0
    pold = np.inf
    if plot:
        import matplotlib.pyplot as plt
        ax = plt.gca()
    while True:
        count += 1
        if count > maxit:
            break
        # 3. Retriangulation by the Delaunay algorithm
        with np.errstate(invalid="ignore"):
            moved = np.max(np.sqrt(((p - pold) ** 2).sum(axis=1)) / h0) > ttol
        if moved:
            pold = p.copy()
            t = Delaunay(p).simplices                      # List of triangles
            pmid = (p[t[:, 0], :] + p[t[:, 1], :] + p[t[:, 2], :]) / 3
            t = t[fd(pmid, *args) < -geps, :]              # Keep interior triangles
            # 4. Describe each bar by a unique pair of nodes
            bars = np.vstack([t[:, [0, 1]], t[:, [0, 2]], t[:, [1, 2]]])
            bars = np.unique(np.sort(bars, axis=1), axis=0)
            # 5. Graphical output of the current mesh
            if plot:
                ax.cla()
                ax.triplot(p[:, 0], p[:, 1], t, color="k", lw=0.5)
                ax.set_aspect("equal")
                ax.figure.canvas.draw_idle()
                plt.pause(0.001)
        # 6. Move mesh points based on bar lengths L and forces F
        barvec = p[bars[:, 0], :] - p[bars[:, 1], :]       # List of bar vectors
        L = np.sqrt((barvec ** 2).sum(axis=1))             # Bar lengths
        hbars = fh((p[bars[:, 0], :] + p[bars[:, 1], :]) / 2, *args)
        L0 = hbars * Fscale * np.sqrt((L ** 2).sum() / (hbars ** 2).sum())  # Desired lengths
        # Density control - remove points that are too close
        if count % densityctrlfreq == 0 and np.any(L0 > 2 * L):
            rm = np.setdiff1d(bars[L0 > 2 * L, :].ravel(), np.arange(nfix))
            p = np.delete(p, rm, axis=0)
            N = p.shape[0]
            pold = np.inf
            continue
        F = np.maximum(L0 - L, 0)                          # Bar forces (scalars)
        Fvec = (F / L)[:, None] * barvec                   # Bar forces (x,y components)
        Ftot = np.zeros((N, 2))
        np.add.at(Ftot, bars[:, 0], Fvec)
        np.add.at(Ftot, bars[:, 1], -Fvec)
        Ftot[:nfix, :] = 0                                 # Force = 0 at fixed points
        p = p + deltat * Ftot                              # Update node positions
        # 7. Bring outside points back to the boundary
        d = fd(p, *args)
        ix = d > 0                                         # Find points outside (d>0)
        dgradx = (fd(np.column_stack([p[ix, 0] + deps, p[ix, 1]]), *args) - d[ix]) / deps
        dgrady = (fd(np.column_stack([p[ix, 0], p[ix, 1] + deps]), *args) - d[ix]) / deps
        dgrad2 = dgradx ** 2 + dgrady ** 2
        p[ix, :] = p[ix, :] - np.column_stack([d[ix] * dgradx / dgrad2, d[ix] * dgrady / dgrad2])
        # 8. Termination criterion: All interior nodes move less than dptol (scaled)
        interior = d < -geps
        if interior.any() and np.max(np.sqrt(((deltat * Ftot[interior, :]) ** 2).sum(axis=1)) / h0) < dptol:
            break

    # Clean up
    p, t, _ = fixmesh(p, t)
    return p, t
