"""T4 order-of-accuracy study on UNSTRUCTURED triangle meshes (Part 4, item 3).

Same problem as P3.4Converg.py: beta = (1, 1)/sqrt(2), q0 = exp(-(x1^2 + x2^2)/2), periodic on
(-3, 3)^2, T = 6 sqrt(2) (one full period in each direction), first order.

Mesh: level n = n x n squares, each split into two triangles with alternating diagonals
(mesh.build_triangulated_box_mesh), every node then moved randomly by up to JITTER/2 of the
cell size, so the triangles are irregular. Periodic sides are connected through the neighbor
arrays. h = sqrt(area / ncells), so h is ~0.71 x the square mesh's h at the same n.
The error uses the exact solution at the cell centroids (no grid for cell averages), an
O(h^2) approximation that does not affect a first-order rate.

Run from anywhere:  python tests/P3.4/P3.4UnstructConverg.py
Writes tables and plots to tests/P3.4/convergence/ (names T4_unstructured_*).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "post_processing_utilities"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_triangulated_box_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper
from convergence import convergence_study, periodic_wrap

END_TIME = 6.0 * np.sqrt(2.0)
BETA = np.array([1.0, 1.0]) / np.sqrt(2.0)
JITTER = 0.2                    # node displacement, fraction of the cell size (0 = split squares)
LEVELS = [20, 40, 80]           # starting levels; refined further until the order settles
# triangles: 2 cells per square and a ~5x smaller time step than squares, so the cap is lower
ADAPT = dict(order_tol=0.05, max_levels=8, max_ncells=2 * 160 * 160)
OUT = Path(__file__).resolve().parent / "convergence"


def ic(x1, x2):
    return np.exp(-0.5 * (x1 ** 2 + x2 ** 2))


def exact(t, x1, x2):
    return ic(periodic_wrap(x1 - BETA[0] * t, -3.0, 3.0), periodic_wrap(x2 - BETA[1] * t, -3.0, 3.0))


def build(n):
    mesh = build_triangulated_box_mesh([-3.0, -3.0], [3.0, 3.0], [n, n], periodic=True,
                                       jitter=JITTER, seed=n)
    claw = LinearAdvectionDiffusion(mesh, beta=BETA[:, None])
    claw.set_initial_condition(ic)
    return TimeStepper(claw, RiemannSolver(claw, p=1), type="rk4", cfl=0.4)


if __name__ == "__main__":
    convergence_study(build, exact, END_TIME, LEVELS, name="T4_unstructured", out_dir=OUT, **ADAPT,
                      expected_order=1)
