import numpy as np
from scipy.io import savemat

from cfdedu_py.geom.define_nodes_bndy_master_simp import define_nodes_bndy_master_simp
from cfdedu_py.mesh.create_mesh import create_mesh
from cfdedu_py.mesh.construct_e2bnd_from_bndlbl import construct_e2bnd_from_bndlbl
from cfdedu_py.mesh.distmesh.distance_functions import huniform
from cfdedu_py.mesh.distmesh.distmesh2d import distmesh2d
from cfdedu_py.mesh.sgndist.sgndist import create_sgndist_regpoly0
from cfdedu_py.mesh.load_mesh import _MESH_DIR


def generate_umesh2d_regpoly0(cfg, nref, save=True, dire=None, plot=False, rng=None):
    """Generate mesh of regular polygon with CFG+3 vertices at refinement
    level NREF using DistMesh. If SAVE, the mesh is written to a MAT file in
    DIRE (default: the package mesh database) in the format used by load_mesh
    (1-based e2vcg). Returns the mesh structure."""
    sgndist = create_sgndist_regpoly0(cfg)
    sgndist_info = np.array(["create_sgndist_regpoly0", cfg], dtype=object)
    xy = sgndist.pars.xy.T
    N = xy.shape[0] - 1

    # Generate mesh using DistMesh (fix points around sharp features)
    fix = xy
    bbox = [[fix[:, 0].min(), fix[:, 1].min()], [fix[:, 0].max(), fix[:, 1].max()]]
    p0, t0 = distmesh2d(sgndist.fd, huniform, 0.25 / np.sqrt(2) ** nref, bbox, fix, rng=rng)
    xcg0, e2vcg0 = p0.T, t0.T

    # Label boundaries
    ax = None
    if plot:
        import matplotlib.pyplot as plt
        from cfdedu_py.mesh.distmesh.simpplot import simpplot
        plt.figure()
        ax = simpplot(p0, t0)
        ax.plot(fix[:, 0], fix[:, 1], "ks")

    seg = [xy[k:k + 2, :] for k in range(N)]
    f2n = define_nodes_bndy_master_simp(2, 1)[1]
    bndlbl_fcn = lambda x_: _label_boundary_regpoly0(x_, seg, 1e-6, ax)
    e2bnd = construct_e2bnd_from_bndlbl(bndlbl_fcn, xcg0, e2vcg0, f2n)

    msh = create_mesh("simp", xcg0, e2vcg0, e2bnd)
    if save:
        dire = _MESH_DIR if dire is None else dire
        savemat(f"{dire}/regpoly0cfg{cfg}-simp-nref{nref}p1.mat",
                {"xcg": xcg0, "e2vcg": (e2vcg0 + 1).astype(np.uint16), "e2bnd": e2bnd,
                 "sgndist_info": sgndist_info})
    return msh


def _label_boundary_regpoly0(xfc, seg, tol, ax):
    col = ["b", "r", "m", "c", "k", "g", "y"]
    for k, s in enumerate(seg):
        a = (xfc[0, :] - s[0, 0]) * (s[1, 1] - s[0, 1])
        b = (xfc[1, :] - s[0, 1]) * (s[1, 0] - s[0, 0])
        if np.all(np.abs(a - b) < tol):
            if ax is not None:
                ax.plot(xfc[0, :], xfc[1, :], col[k % 7] + ("o-" if k < 7 else "o--"), lw=3)
            return k + 1
    raise ValueError("Not supported")
