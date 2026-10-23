"""Mesh demos (cell-by-cell translation of mesh_demos.m).

Run all with ``python -m cfdedu_py.mesh_demos`` or call the ``demo_*`` functions.
"""
import matplotlib.pyplot as plt
import numpy as np

from cfdedu_py.mesh.create_cart_mesh import create_cart_mesh
from cfdedu_py.mesh.create_mesh_cart_with_ghost_cells import create_mesh_cart_with_ghost_cells
from cfdedu_py.mesh.distmesh.distance_functions import ddiff, drectangle
from cfdedu_py.mesh.load_mesh import load_mesh
from cfdedu_py.util.struct import struct
from cfdedu_py.util.viz_fcnsp_msh_legacy import viz_fcnsp_msh_legacy


def demo_cartesian_box():
    """Cartesian mesh, box"""
    # Setup distance function (trivial in this case)
    sgndist = struct(fd=lambda p_: -np.ones(p_.shape[0]), pars=None)

    # Label boundaries
    bndlbl_fcn = lambda x_: (1 * np.all(x_[0, :] < 1e-12) + 2 * np.all(x_[1, :] < 1e-12)
                             + 3 * np.all(x_[0, :] > 1 - 1e-12) + 4 * np.all(x_[1, :] > 1 - 1e-12))

    # Create mesh
    xcart = [np.linspace(0, 1, 10), np.linspace(0, 1, 10)]
    msh = create_cart_mesh(xcart, sgndist, bndlbl_fcn, False)

    # Plot mesh, highlight each boundary
    for k in range(1, 5):
        ax = viz_fcnsp_msh_legacy(None, msh, None, None, k)
        ax.set_title(f"Boundary {k}")

    # Elementwise constant function
    xc = msh.transf_data.xc
    U = np.sin(2 * np.pi * xc[0, :]) * np.cos(2 * np.pi * xc[1, :])
    viz_fcnsp_msh_legacy(None, msh, U)

    # Elementwise linear function
    x = msh.xcg[:, msh.e2vcg]
    U = np.sin(2 * np.pi * x[0]) * np.cos(2 * np.pi * x[1])
    viz_fcnsp_msh_legacy(None, msh, U)

    # Periodic mesh: compare e2bnd
    msh_per = create_cart_mesh(xcart, sgndist, bndlbl_fcn, True)
    print(msh.e2bnd)
    print(msh_per.e2bnd)
    return msh, msh_per


def demo_cartesian_ghost_cells():
    """Cartesian mesh, difference of rectangles, ghost cells"""
    # Setup distance function (difference of rectangles)
    sgndist = struct(fd=lambda p_: ddiff(drectangle(p_, 0, 3, 0, 1), drectangle(p_, 0.6, 3, 0, 0.2)),
                     pars=None)

    # Label boundaries
    bndlbl_fcn = lambda x_: (1 * np.all(x_[0, :] < 1e-12) + 2 * np.all(x_[0, :] > 3 - 1e-12)
                             + 3 * (not np.all(x_[0, :] < 1e-12) and not np.all(x_[0, :] > 3 - 1e-12)))

    # Create mesh, visualize
    xcart = [np.linspace(0, 3, 15), np.linspace(0, 1, 5)]
    msh = create_cart_mesh(xcart, sgndist, bndlbl_fcn, False)
    viz_fcnsp_msh_legacy(None, msh)

    # Create mesh with ghost cells, plot center of non-ghost cells
    mshg = create_mesh_cart_with_ghost_cells(msh)
    ax = viz_fcnsp_msh_legacy(None, mshg)
    xc = msh.transf_data.xc
    ax.plot(xc[0, :], xc[1, :], "ro")
    return msh, mshg


def demo_unstructured_regpoly():
    """Unstructured mesh, regular polygon (pentagon)"""
    msh = load_mesh("regpoly0cfg2", "simp", 0, 1)
    ax = viz_fcnsp_msh_legacy(None, msh)

    # Plot element/face centers
    xc = msh.transf_data.xc
    ax.plot(xc[0, :], xc[1, :], "ro")

    xcf = msh.transf_data.xcf
    ax.plot(xcf[0].ravel(order="F"), xcf[1].ravel(order="F"), "bx")

    # Plot outward normals
    N = msh.transf_data.Nf
    ax.quiver(xcf[0].ravel(order="F"), xcf[1].ravel(order="F"),
              N[0].ravel(order="F"), N[1].ravel(order="F"))
    return msh


def demo_unstructured_nd():
    """Unstructured mesh, ND"""
    msh = load_mesh("nd0", "simp", 0, 1)
    viz_fcnsp_msh_legacy(None, msh)
    return msh


if __name__ == "__main__":
    demo_cartesian_box()
    demo_cartesian_ghost_cells()
    demo_unstructured_regpoly()
    demo_unstructured_nd()
    plt.show()
