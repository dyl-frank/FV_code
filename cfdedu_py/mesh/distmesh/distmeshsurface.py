import numpy as np

from cfdedu_py.mesh.distmesh.mesh_utils import mkt2t


def _triqual3(p1, p2, p3):
    d12, d13, d23 = p2 - p1, p3 - p1, p3 - p2
    vol = np.linalg.norm(np.cross(d12, d13)) / 2.0
    den = d12 @ d12 + d13 @ d13 + d23 @ d23
    return 6.928203230275509 * vol / den


def _trinormal3(p1, p2, p3):
    n = np.cross(p2 - p1, p3 - p1)
    return n / np.linalg.norm(n)


def trisurfupd(t, t2t, t2n, p):
    """Edge flips to improve the quality of a triangulated surface.

    (MEX file in the MATLAB original.) T is (NT, 3), T2T/T2N the connectivities
    from mkt2t (-1 for none), P (NP, 3). Returns updated copies of (t, t2t, t2n)."""
    t, t2t, t2n = t.copy(), t2t.copy(), t2n.copy()
    mod3x1 = [1, 2, 0]
    mod3x2 = [2, 0, 1]
    tq = lambda tri: _triqual3(p[tri[0]], p[tri[1]], p[tri[2]])
    tn = lambda tri: _trinormal3(p[tri[0]], p[tri[1]], p[tri[2]])
    for t1 in range(t.shape[0]):
        for n1 in range(3):
            t2 = t2t[t1, n1]
            if t2 < 0:
                continue
            q1, q2 = tq(t[t1]), tq(t[t2])
            minqold = min(q1, q2)
            if minqold >= 0.9:
                continue
            n2 = t2n[t1, n1]
            tix11, tix12 = mod3x1[n1], mod3x2[n1]
            tix21, tix22 = mod3x1[n2], mod3x2[n2]
            newt = [t[t1].copy(), t[t2].copy()]
            # Swap edge
            newt[0][tix12] = newt[1][n2]
            newt[1][tix22] = newt[0][n1]
            minqnew = min(tq(newt[0]), tq(newt[1]))
            if minqnew <= minqold + 0.025:
                continue
            flip = (tn(t[t1]) @ tn(t[t2]) > 0) and (tn(newt[0]) @ tn(newt[1]) > 0)
            if not flip:
                continue
            # Insert new triangles
            t[t1], t[t2] = newt[0], newt[1]
            # Update t2t and t2n
            nbt, nbn = t2t[t2, tix21], t2n[t2, tix21]
            t2t[t1, n1], t2n[t1, n1] = nbt, nbn
            if nbt >= 0:
                t2t[nbt, nbn], t2n[nbt, nbn] = t1, n1
            nbt, nbn = t2t[t1, tix11], t2n[t1, tix11]
            t2t[t2, n2], t2n[t2, n2] = nbt, nbn
            if nbt >= 0:
                t2t[nbt, nbn], t2n[nbt, nbn] = t2, n2
            t2t[t1, tix11], t2n[t1, tix11] = t2, tix21
            t2t[t2, tix21], t2n[t2, tix21] = t1, tix11
    return t, t2t, t2n


def distmeshsurface(fd, fh, h0, bbox, *args, plot=False):
    """3-D surface mesh generator using distance functions.

    p, t = distmeshsurface(fd, fh, h0, bbox, *fparams)

    Doesn't work too well for nonuniform size functions. No support for fixed
    points. The initial surface is extracted with ``skimage.measure.marching_cubes``
    (replacing MATLAB's ``isosurface``), so scikit-image is required."""
    try:
        from skimage.measure import marching_cubes
    except ImportError as err:
        raise ImportError("distmeshsurface requires scikit-image (pip install scikit-image)") from err

    bbox = np.asarray(bbox, dtype=float)
    dptol, ttol, Fscale, deltat = 1e-4, 0.1, 1.2, 0.2
    deps = np.sqrt(np.finfo(float).eps) * h0

    # 1. Initial distribution in bounding box (isosurface from grid)
    ax = [np.arange(bbox[0, i], bbox[1, i] + 1e-10 * h0, h0) for i in range(3)]
    x, y, z = np.meshgrid(*ax, indexing="ij")
    pts = np.column_stack([x.ravel(order="F"), y.ravel(order="F"), z.ravel(order="F")])
    vol = fd(pts, *args).reshape(x.shape, order="F")
    verts, faces, _, _ = marching_cubes(vol, 0.0, spacing=(h0, h0, h0))
    p = verts + bbox[0, :]
    t = faces.astype(int)
    t2t, t2n = mkt2t(t)
    N = p.shape[0]

    pold = np.inf
    while True:
        p0 = p.copy()
        # 3. Retriangulation
        with np.errstate(invalid="ignore"):
            moved = np.max(np.sqrt(((p - pold) ** 2).sum(axis=1)) / h0) > ttol
        if moved:
            pold = p.copy()
            t, t2t, t2n = trisurfupd(t, t2t, t2n, p)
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
        Ftot = np.zeros((N, 3))
        np.add.at(Ftot, bars[:, 0], Fvec)
        np.add.at(Ftot, bars[:, 1], -Fvec)
        p = p + deltat * Ftot
        # 7. Bring all points back to the boundary
        d = fd(p, *args)
        grad = np.zeros_like(p)
        for k in range(3):
            q = p.copy()
            q[:, k] += deps
            grad[:, k] = (fd(q, *args) - d) / deps
        dgrad2 = (grad ** 2).sum(axis=1)
        p = p - (d / dgrad2)[:, None] * grad
        # 8. Termination criterion
        if np.max(np.sqrt(((p - p0) ** 2).sum(axis=1)) / h0) < dptol:
            break
    return p, t
