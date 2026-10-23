import numpy as np
from scipy.io import savemat

from cfdedu_py.geom.define_nodes_bndy_master_simp import define_nodes_bndy_master_simp
from cfdedu_py.mesh.create_mesh import create_mesh
from cfdedu_py.mesh.construct_e2bnd_from_bndlbl import construct_e2bnd_from_bndlbl
from cfdedu_py.mesh.distmesh.distance_functions import dcircle, dpoly
from cfdedu_py.mesh.distmesh.distmesh2d import distmesh2d
from cfdedu_py.mesh.sgndist.sgndist import create_sgndist_nacasym0
from cfdedu_py.mesh.load_mesh import _MESH_DIR


def generate_umesh2d_nacasym0(cfg, nref, save=True, dire=None, plot=False, rng=None):
    """Generate mesh of NACA0012 airfoil (configuration CFG, refinement level
    NREF) using DistMesh. If SAVE, the mesh is written to a MAT file in DIRE
    (default: the package mesh database) in the format used by load_mesh
    (1-based e2vcg). Returns the mesh structure."""
    sgndist = create_sgndist_nacasym0(cfg)
    sgndist_info = np.array(["create_sgndist_nacasym0", cfg], dtype=object)
    circx = sgndist.pars.circx
    circr = sgndist.pars.circr
    fix = np.array([[0, 0], [1, 0], [circx - circr, 0], [circx + circr, 0]], dtype=float)

    # Refinement function
    hlead, htrail, hmax = 0.008, 0.03, 5

    def fh(p):
        h = np.minimum(hlead + 0.1 * dcircle(p, 0, 0, 0), htrail + 0.3 * dcircle(p, 1, 0, 0))
        for xl in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85):
            h = np.minimum(h, 0.02 + 0.04 * np.abs(dpoly(p, np.array([[xl, 0], [xl, 1.1]]))))
        return np.minimum(h, hmax)

    N = int(np.floor(0.1 / (0.05 / np.sqrt(2) ** nref) + 0.5))
    xi = np.linspace(0.9, 1, N)
    yi = sgndist.pars.yfcn(xi)
    fix = np.vstack([fix, np.column_stack([xi, yi])])
    _, first = np.unique(fix, axis=0, return_index=True)     # unique rows, 'stable'
    fix = fix[np.sort(first), :]

    # Generate mesh using DistMesh
    bbox = [[circx - circr, -0.5], [circx + circr, circr]]
    p0, t0 = distmesh2d(sgndist.fd, fh, 0.05 / np.sqrt(2) ** nref, bbox, fix, 1000, rng=rng)
    xcg0, e2vcg0 = p0.T, t0.T

    # Label boundaries
    ax = None
    if plot:
        import matplotlib.pyplot as plt
        from cfdedu_py.mesh.distmesh.simpplot import simpplot
        plt.figure()
        ax = simpplot(p0, t0)
        ax.plot(fix[:, 0], fix[:, 1], "ks")

    f2n = define_nodes_bndy_master_simp(2, 1)[1]
    bndlbl_fcn = lambda x_: _label_boundary_nacasym0(x_, circx, circr, 1e-4, ax)
    e2bnd = construct_e2bnd_from_bndlbl(bndlbl_fcn, xcg0, e2vcg0, f2n)

    msh = create_mesh("simp", xcg0, e2vcg0, e2bnd)
    if save:
        dire = _MESH_DIR if dire is None else dire
        savemat(f"{dire}/nacasym0cfg{cfg}-simp-nref{nref}p1.mat",
                {"xcg": xcg0, "e2vcg": (e2vcg0 + 1).astype(np.uint16), "e2bnd": e2bnd,
                 "sgndist_info": sgndist_info})
    return msh


def _label_boundary_nacasym0(xfc, circx, circr, tol, ax):
    """1: symmetry line, 3: farfield, 2: airfoil."""
    if np.all(xfc[1, :] < tol):
        bndlbl, sty = 1, "bo-"
    elif np.all((xfc[0, :] - circx) ** 2 + xfc[1, :] ** 2 > circr ** 2 - tol):
        bndlbl, sty = 3, "ro-"
    else:
        bndlbl, sty = 2, "ko-"
    if ax is not None:
        ax.plot(xfc[0, :], xfc[1, :], sty, lw=3)
    return bndlbl
