"""Simplex-mesh utilities (volumes, quality, boundary edges, refinement, ...)."""
from math import factorial

import numpy as np


def simpvol(p, t):
    """Simplex volume."""
    dim = p.shape[1]
    if dim == 1:
        return p[t[:, 1], :] - p[t[:, 0], :]
    d12 = p[t[:, 1], :] - p[t[:, 0], :]
    if dim == 2:
        d13 = p[t[:, 2], :] - p[t[:, 0], :]
        return (d12[:, 0] * d13[:, 1] - d12[:, 1] * d13[:, 0]) / 2
    if dim == 3:
        d13 = p[t[:, 2], :] - p[t[:, 0], :]
        d14 = p[t[:, 3], :] - p[t[:, 0], :]
        return np.einsum("ij,ij->i", np.cross(d12, d13), d14) / 6
    v = np.zeros(t.shape[0])
    for ii in range(t.shape[0]):
        A = np.zeros((dim + 1, dim + 1))
        A[:, 0] = 1
        for jj in range(dim + 1):
            A[jj, 1:] = p[t[ii, jj], :]
        v[ii] = np.linalg.det(A)
    return v / factorial(dim)


def simpqual(p, t, type=1):
    """Simplex quality. TYPE 1: radius ratio (default); TYPE 2: approximate."""
    dim = p.shape[1]
    nrm = lambda a: np.sqrt((a ** 2).sum(axis=1))
    if type == 1:
        if dim == 1:
            return np.ones(t.shape[0])
        if dim == 2:
            a = nrm(p[t[:, 1], :] - p[t[:, 0], :])
            b = nrm(p[t[:, 2], :] - p[t[:, 0], :])
            c = nrm(p[t[:, 2], :] - p[t[:, 1], :])
            r = 0.5 * np.sqrt((b + c - a) * (c + a - b) * (a + b - c) / (a + b + c))
            R = a * b * c / np.sqrt((a + b + c) * (b + c - a) * (c + a - b) * (a + b - c))
            return 2 * r / R
        if dim == 3:
            d12 = p[t[:, 1], :] - p[t[:, 0], :]
            d13 = p[t[:, 2], :] - p[t[:, 0], :]
            d14 = p[t[:, 3], :] - p[t[:, 0], :]
            d23 = p[t[:, 2], :] - p[t[:, 1], :]
            d24 = p[t[:, 3], :] - p[t[:, 1], :]
            d34 = p[t[:, 3], :] - p[t[:, 2], :]
            v = np.abs(np.einsum("ij,ij->i", np.cross(d12, d13), d14)) / 6
            s1 = nrm(np.cross(d12, d13)) / 2
            s2 = nrm(np.cross(d12, d14)) / 2
            s3 = nrm(np.cross(d13, d14)) / 2
            s4 = nrm(np.cross(d23, d24)) / 2
            p1 = nrm(d12) * nrm(d34)
            p2 = nrm(d23) * nrm(d14)
            p3 = nrm(d13) * nrm(d24)
            return 216 * v ** 2 / (s1 + s2 + s3 + s4) / np.sqrt(
                (p1 + p2 + p3) * (p1 + p2 - p3) * (p1 + p3 - p2) * (p2 + p3 - p1))
        raise NotImplementedError("Dimension not implemented.")
    elif type == 2:
        sq = lambda a: (a ** 2).sum(axis=1)
        if dim == 1:
            return np.ones(t.shape[0])
        if dim == 2:
            d12 = sq(p[t[:, 1], :] - p[t[:, 0], :])
            d13 = sq(p[t[:, 2], :] - p[t[:, 0], :])
            d23 = sq(p[t[:, 2], :] - p[t[:, 1], :])
            return 4 * np.sqrt(3) * np.abs(simpvol(p, t)) / (d12 + d13 + d23)
        if dim == 3:
            d = [sq(p[t[:, j], :] - p[t[:, i], :]) for i, j in
                 [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]]
            return 216 * np.abs(simpvol(p, t)) / np.sqrt(3) / sum(d) ** 1.5
        raise NotImplementedError("Dimension not implemented.")
    raise ValueError("Incorrect type.")


def circumcenter(p, t):
    """Circumcenters (nt, 2) and circumradii (nt,) of the triangles."""
    nt = t.shape[0]
    pc = np.zeros((nt, 2))
    r = np.zeros(nt)
    for it in range(nt):
        ct = t[it, :]
        dp1 = p[ct[1], :] - p[ct[0], :]
        dp2 = p[ct[2], :] - p[ct[0], :]
        mid1 = (p[ct[1], :] + p[ct[0], :]) / 2
        mid2 = (p[ct[2], :] + p[ct[0], :]) / 2
        s = np.linalg.solve(np.array([[-dp1[1], dp2[1]], [dp1[0], -dp2[0]]]), -mid1 + mid2)
        cpc = mid1 + s[0] * np.array([-dp1[1], dp1[0]])
        pc[it, :] = cpc
        r[it] = np.linalg.norm(p[ct[0], :] - cpc)
    return pc, r


def uniformity(p, t, fh, *args):
    pc, r = circumcenter(p, t)
    hc = fh(pc, *args)
    sz = r / hc
    return np.std(sz, ddof=1) / np.mean(sz)


def fixmesh(p, t=None, ptol=None):
    """Remove duplicated/unused nodes and fix element orientation.
    Returns (p, t, pix)."""
    if ptol is None:
        ptol = 1024 * np.finfo(float).eps
    if t is not None and (p.size == 0 or t.size == 0):
        return p, t, np.arange(p.shape[0])
    snap = (p.max(axis=0) - p.min(axis=0)).max() * ptol
    _, ix, jx = np.unique(np.round(p / snap) * snap, axis=0, return_index=True, return_inverse=True)
    jx = jx.ravel()
    p = p[ix, :]
    if t is None:
        return p, None, ix
    t = jx[t]
    pix, jx1 = np.unique(t.ravel(), return_inverse=True)
    t = jx1.reshape(t.shape)
    p = p[pix, :]
    pix = ix[pix]
    if t.shape[1] == p.shape[1] + 1:
        flip = simpvol(p, t) < 0
        t[flip, :2] = t[flip, :2][:, ::-1]
    return p, t, pix


def boundedges(p, t):
    """Boundary edges of a triangular mesh, oriented (rows of node pairs)."""
    edges = np.vstack([t[:, [0, 1]], t[:, [0, 2]], t[:, [1, 2]]])
    node3 = np.concatenate([t[:, 2], t[:, 1], t[:, 0]])
    edges = np.sort(edges, axis=1)
    _, ix, cnt = np.unique(edges, axis=0, return_index=True, return_counts=True)
    qx = np.flatnonzero(cnt == 1)
    e = edges[ix[qx], :]
    node3 = node3[ix[qx]]
    v1 = p[e[:, 1], :] - p[e[:, 0], :]
    v2 = p[node3, :] - p[e[:, 0], :]
    flip = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0] > 0
    e[flip, :] = e[flip, :][:, ::-1]
    return e


def surftri(p, t):
    """Surface triangles of a tetrahedral mesh."""
    faces = np.vstack([t[:, [0, 1, 2]], t[:, [0, 1, 3]], t[:, [0, 2, 3]], t[:, [1, 2, 3]]])
    node4 = np.concatenate([t[:, 3], t[:, 2], t[:, 1], t[:, 0]])
    faces = np.sort(faces, axis=1)
    _, ix, cnt = np.unique(faces, axis=0, return_index=True, return_counts=True)
    qx = np.flatnonzero(cnt == 1)
    tri = faces[ix[qx], :]
    node4 = node4[ix[qx]]
    v1 = p[tri[:, 1], :] - p[tri[:, 0], :]
    v2 = p[tri[:, 2], :] - p[tri[:, 0], :]
    v3 = p[node4, :] - p[tri[:, 0], :]
    flip = np.einsum("ij,ij->i", np.cross(v1, v2), v3) > 0
    tri[flip, 1:] = tri[flip, 1:][:, ::-1]
    return tri


def bndproj(p, t, fd, *args):
    """Project boundary points to the true boundary."""
    p = np.array(p, dtype=float)
    deps = np.sqrt(np.finfo(float).eps) * (p.max(axis=0) - p.min(axis=0)).max()
    if p.shape[1] == 2:
        e = np.unique(boundedges(p, t).ravel())
    else:
        tri = t if t.shape[1] == 3 else surftri(p, t)
        e = np.unique(tri.ravel())
    d = fd(p[e, :], *args)
    grad = np.zeros((e.size, p.shape[1]))
    for k in range(p.shape[1]):
        q = p[e, :].copy()
        q[:, k] += deps
        grad[:, k] = (fd(q, *args) - d) / deps
    dgrad2 = (grad ** 2).sum(axis=1)
    dgrad2[dgrad2 == 0] = 1
    p[e, :] = p[e, :] - (d / dgrad2)[:, None] * grad
    return p


def mkt2t(t):
    """Element connectivities from element indices.

    Returns (t2t, t2n): t2t[i, j] is the element adjacent to face j of element
    i (-1 if none) and t2n[i, j] its local face number (-1 if none). Face j is
    opposite node j."""
    nt = t.shape[0]
    dim = t.shape[1] - 1
    if dim == 1:
        edges = np.concatenate([t[:, 1], t[:, 0]])[:, None]
    elif dim == 2:
        edges = np.vstack([t[:, [1, 2]], t[:, [2, 0]], t[:, [0, 1]]])
    elif dim == 3:
        edges = np.vstack([t[:, [1, 2, 3]], t[:, [2, 3, 0]], t[:, [3, 0, 1]], t[:, [0, 1, 2]]])
    else:
        raise ValueError("Dimension not supported")
    ts = np.column_stack([np.tile(np.arange(nt), dim + 1), np.repeat(np.arange(dim + 1), nt)])
    edges = np.sort(edges, axis=1)
    _, jx = np.unique(edges, axis=0, return_inverse=True)
    jx = jx.ravel()
    order = np.argsort(jx, kind="stable")
    jx = jx[order]
    ts = ts[order, :]
    ix = np.flatnonzero(np.diff(jx) == 0)
    ts1, ts2 = ts[ix, :], ts[ix + 1, :]
    t2t = -np.ones((nt, dim + 1), dtype=int)
    t2n = -np.ones((nt, dim + 1), dtype=int)
    t2t[ts1[:, 0], ts1[:, 1]] = ts2[:, 0]
    t2t[ts2[:, 0], ts2[:, 1]] = ts1[:, 0]
    t2n[ts1[:, 0], ts1[:, 1]] = ts2[:, 1]
    t2n[ts2[:, 0], ts2[:, 1]] = ts1[:, 1]
    return t2t, t2n


def uniref(p, t, nref=1, fd=None, *args):
    """Uniform mesh refinement (1D and 2D)."""
    dim = t.shape[1] - 1
    for _ in range(nref):
        np_, nt = p.shape[0], t.shape[0]
        if dim == 1:
            pmid = (p[t[:, 0], :] + p[t[:, 1], :]) / 2
            t12 = np.arange(nt) + np_
            t = np.vstack([np.column_stack([t[:, 0], t12]), np.column_stack([t12, t[:, 1]])])
            p = np.vstack([p, pmid])
        elif dim == 2:
            pair = np.vstack([t[:, [0, 1]], t[:, [0, 2]], t[:, [1, 2]]])
            pair, pairj = np.unique(np.sort(pair, axis=1), axis=0, return_inverse=True)
            pairj = pairj.ravel()
            pmid = (p[pair[:, 0], :] + p[pair[:, 1], :]) / 2
            t1, t2, t3 = t[:, 0], t[:, 1], t[:, 2]
            t12 = pairj[:nt] + np_
            t13 = pairj[nt:2 * nt] + np_
            t23 = pairj[2 * nt:] + np_
            t = np.vstack([np.column_stack([t1, t12, t13]), np.column_stack([t12, t23, t13]),
                           np.column_stack([t2, t23, t12]), np.column_stack([t3, t13, t23])])
            p = np.vstack([p, pmid])
        else:
            raise NotImplementedError("Not implemented.")
        if fd is not None:
            for _ in range(5):
                p = bndproj(p, t, fd, *args)
    return p, t
