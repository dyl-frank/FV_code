import numpy as np


def viz_fcnsp_msh_legacy(ax, msh, udg=None, opts=None, which_bnd=None):
    """Visualize finite element mesh and solution.

    AX : matplotlib Axes in which to plot (None to create a new figure/axes;
      3-D meshes and ``plot_surf`` need a 3-D axes, which is created if None)
    MSH : see notation.md
    UDG : (NNODE_PER_ELEM, NELEM) or (NELEM,) scalar quantity to plot
      (None: plot only the mesh)
    OPTS : dict of visualization options
      - plot_nodes : bool : Whether to plot nodes (False)
      - plot_surf : bool : Whether to plot as surface (2D only) (False)
      - plot_elem : bool : Whether to plot elements (True)
      - plot_elem_num : bool : Whether to plot element numbers (False)
    WHICH_BND : boundary tags (values in E2BND) of surfaces to plot (3d) or
      highlight (2d). Default in 1d/2d is none, default in 3d is all tags.

    Returns the axes."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    porder = msh.porder
    nv, nelem = msh.e2vcg.shape
    f2n = msh.lfcnsp.geom.f2n
    nf = f2n.shape[1]
    ndim = msh.ndim
    xcg, e2vcg, e2bnd = msh.xcg, msh.e2vcg, msh.e2bnd
    xdg_ref = xcg[:, e2vcg]                                  # (ndim, nv, nelem)

    # Default arguments
    opts = {} if opts is None else opts
    if which_bnd is None:
        which_bnd = np.unique(e2bnd[~np.isnan(e2bnd)]) if ndim == 3 else np.array([])
    which_bnd = np.atleast_1d(which_bnd)

    plot_soln = udg is not None and np.size(udg) > 0
    plot_nodes = opts.get("plot_nodes", False)
    plot_surf = opts.get("plot_surf", False)
    plot_elem = opts.get("plot_elem", True)
    plot_elem_num = opts.get("plot_elem_num", False)

    # Solution at the nodes of each element: (nv, nelem)
    if not plot_soln:
        udg = np.zeros((nv, nelem))
    else:
        udg = np.asarray(udg, dtype=float)
        if udg.size == nelem:
            udg = np.tile(udg.reshape(1, nelem, order="F"), (nv, 1))
        elif udg.size == nv * nelem:
            udg = udg.reshape(nv, nelem, order="F")
        else:
            raise ValueError("udg incorrect size")

    # Create figure, axes (add onto axes, not overwrite)
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d") if (ndim == 3 or (ndim == 2 and plot_surf)) \
            else fig.add_subplot()

    if ndim == 1:
        x = xdg_ref[0]                                       # (nv, nelem)
        if plot_nodes:
            xbndy = np.concatenate([x[0, :], [x[-1, -1]]])
            xint = x[1:-1, :].ravel(order="F")
            ax.plot(xbndy, 0 * xbndy, "bo")
            ax.plot(xbndy, 0 * xbndy, "bx")
            ax.plot(xint, 0 * xint, "bo")
        if plot_elem:
            for e in range(nelem):
                ax.plot([x[0, e], x[-1, e]], [0, 0], "k-", lw=2)
        if plot_soln:
            for e in range(nelem):
                ax.plot(x[:, e], udg[:, e], "b-", lw=2)

    elif ndim == 2:
        # Triangulation of each element (vertices of the polygon only)
        xdg0 = xdg_ref.reshape(ndim, nv * nelem, order="F")  # (2, nv*nelem)
        e2vcg0 = np.arange(nv * nelem).reshape(nv, nelem, order="F")
        idx = [0, 1, 2] if msh.etype == "simp" else [0, 1, 3, 2]
        faces = e2vcg0[idx, :].T                             # (nelem, 3 or 4)
        udg0 = udg.ravel(order="F")

        if plot_soln:
            tris = faces[:, :3] if len(idx) == 3 else np.vstack([faces[:, :3], faces[:, [0, 2, 3]]])
            if plot_surf:
                ax.plot_trisurf(xdg0[0], xdg0[1], udg0, triangles=tris, cmap="viridis", linewidth=0)
                for e in range(nelem):
                    xe, ue = xdg_ref[:, :, e], udg[:, e]
                    for i, j in ([(0, 1), (0, 2), (1, 3), (2, 3)] if msh.etype == "hcube" else []):
                        ax.plot(xe[0, [i, j]], xe[1, [i, j]], ue[[i, j]], "k-")
            else:
                ax.tripcolor(xdg0[0], xdg0[1], tris, udg0, shading="gouraud", cmap="viridis")
        else:
            ax.add_collection(PolyCollection(xdg0.T[faces], facecolor=(0.8, 1.0, 0.8), edgecolor="none"))
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        # Plot element boundaries, if requested
        if plot_elem:
            nr = 2 if porder == 1 else 20
            rk = msh.lfcnsp.geom.rk
            r = np.linspace(rk[0, 0], rk[0, -1], nr)[None, :]
            Qf = msh.lfcnsp.eval_basis_face(r)[:, 0, :, :]   # (nnpe, nr, nf)
            for e in range(nelem):
                xe = xcg[:, e2vcg[:, e]]
                for f in range(nf):
                    xy = xe @ Qf[:, :, f]
                    if e2bnd[f, e] in which_bnd:
                        ax.plot(xy[0], xy[1], "r-", lw=2)
                    else:
                        ax.plot(xy[0], xy[1], "k-", lw=0.8)

        if plot_elem_num:
            for e in range(nelem):
                xy = xcg[:, e2vcg[:, e]].mean(axis=1)
                ax.text(xy[0], xy[1], str(e + 1))

        if plot_nodes:
            ax.plot(xcg[0], xcg[1], "b.", markersize=10)
        ax.autoscale()

    elif ndim == 3:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        import warnings
        warnings.warn("High-order plotting not available for 3D.")

        # Indices that extract only the vertices of the polygon
        M = np.arange((porder + 1) ** 2).reshape(porder + 1, porder + 1, order="F")
        if msh.etype == "simp":
            n = (porder + 1) * (porder + 2) // 2
            idx = [M[0, 0], M[-1, 0], n - 1]
        else:
            idx = [M[0, 0], M[-1, 0], M[-1, -1], M[0, -1]]

        faces = [e2vcg[f2n[:, f], e] for e in range(nelem) for f in range(nf)
                 if e2bnd[f, e] in which_bnd]
        faces = np.array(faces, dtype=int).reshape(-1, f2n.shape[0])[:, idx]
        verts = xcg.T[faces]                                 # (nface, nvert, 3)
        if plot_soln:
            ug = np.zeros(xcg.shape[1])
            ug[e2vcg.ravel(order="F")] = udg.ravel(order="F")
            col = plt.cm.viridis(plt.Normalize()(ug[faces].mean(axis=1)))
            ax.add_collection3d(Poly3DCollection(verts, facecolors=col, edgecolor="k"))
        else:
            ax.add_collection3d(Poly3DCollection(verts, facecolor=(0.8, 1.0, 0.8), edgecolor="k"))
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        if plot_nodes:
            xs = xcg[:, np.unique(faces)]
            ax.plot(xs[0], xs[1], xs[2], "b.", markersize=10)
        lo, hi = xcg.min(axis=1), xcg.max(axis=1)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    else:
        raise ValueError("Dimension not supported")

    if not plot_surf and ndim < 3:
        ax.set_aspect("equal")
    return ax
