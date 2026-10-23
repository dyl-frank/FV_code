import numpy as np

from cfdedu_py.mesh.distmesh.mesh_utils import surftri


def simpplot(p, t, expr=None, bcol=None, icol=None, nodes=0, tris=0, ax=None):
    """Plot a simplex mesh (2-D triangles, or 3-D surface/tetrahedra).

    EXPR is a callable ``f(p) -> bool mask`` selecting the nodes to include
    (3-D only; replaces MATLAB's eval of a string)."""
    import matplotlib.pyplot as plt

    dim = p.shape[1]
    if dim == 2:
        bcol = (0.8, 0.9, 1.0) if bcol is None else bcol
        icol = (0, 0, 0) if icol is None else icol
        if ax is None:
            ax = plt.gca()
        from matplotlib.collections import PolyCollection
        ax.add_collection(PolyCollection(p[t], facecolor=bcol, edgecolor="k"))
        ax.autoscale()
        if nodes == 1:
            ax.plot(p[:, 0], p[:, 1], ".", color=icol, markersize=12)
        elif nodes == 2:
            for ip in range(p.shape[0]):
                ax.text(p[ip, 0], p[ip, 1], str(ip + 1), fontname="serif", fontsize=12)
        if tris == 2:
            for it in range(t.shape[0]):
                pm = p[t[it, :], :].mean(axis=0)
                ax.text(pm[0], pm[1], str(it + 1), fontname="serif", fontsize=12, ha="center")
        ax.set_aspect("equal")
        ax.axis("off")
    elif dim == 3:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        bcol = (0.8, 0.9, 1.0) if bcol is None else bcol
        icol = (0.9, 0.8, 1.0) if icol is None else icol
        if ax is None:
            ax = plt.figure().add_subplot(projection="3d")
        if t.shape[1] == 4:
            tri1 = surftri(p, t)
            if expr is not None:
                incl = np.flatnonzero(expr(p))
                t = t[np.isin(t, incl).any(axis=1), :]
                tri1 = tri1[np.isin(tri1, incl).any(axis=1), :]
                tri2 = surftri(p, t)
                s1 = {tuple(r) for r in tri1.tolist()}
                tri2 = np.array([r for r in tri2.tolist() if tuple(r) not in s1], dtype=int).reshape(-1, 3)
                ax.add_collection3d(Poly3DCollection(p[tri2], facecolor=icol, edgecolor="k"))
        else:
            tri1 = t
            if expr is not None:
                incl = np.flatnonzero(expr(p))
                tri1 = tri1[np.isin(tri1, incl).any(axis=1), :]
        ax.add_collection3d(Poly3DCollection(p[tri1], facecolor=bcol, edgecolor="k"))
        lo, hi = p.min(axis=0), p.max(axis=0)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo)
    else:
        raise ValueError("Unimplemented dimension.")
    return ax
