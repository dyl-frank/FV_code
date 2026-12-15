"""T2 order-of-accuracy study on an UNSTRUCTURED (non-uniform) 1D mesh (Part 4, item 3).

Same problem, exact solution and refinement settings as P3.2Converg.py, first order only
(the minmod reconstruction is Cartesian-only). Mesh: mesh.build_jittered_line_mesh, n line
"simp" cells whose interior nodes are moved randomly by up to JITTER/2 of the cell size, so
cell sizes vary from cell to cell and the run goes through the simplex (unstructured) code
path. The error uses the exact solution at the cell centroids (midpoint rule, O(h^2)).
Writes T2_unstructured_* next to the Cartesian results.

--- original description ---
T2 order-of-accuracy study: 1D linear advection, discontinuous wave (TS1, non-smooth).

Run from anywhere:  python tests/P3.2/P3.2UnstructConverg.py
Writes tables and plots to tests/P3.2/convergence/.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "post_processing_utilities"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_jittered_line_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper
from convergence import convergence_study, periodic_wrap

END_TIME = 2.0
JITTER = 0.2                    # node displacement, fraction of the cell size
LEVELS = [100, 200, 400]          # starting levels; refined further until the order settles
ADAPT = dict(order_tol=0.05, max_levels=8, max_ncells=12800)
OUT = Path(__file__).resolve().parent / "convergence"


def ic(x):
    x = np.asarray(x, dtype=float)
    q = np.zeros_like(x)
    m = (-0.8 <= x) & (x <= -0.6)
    q[m] = np.exp(-np.log(2.0) * (x[m] + 0.7) ** 2 / 0.0009)
    m = (-0.4 <= x) & (x <= -0.2)
    q[m] = 1.0
    m = (0.0 <= x) & (x <= 0.2)
    q[m] = 1.0 - np.abs(10.0 * (x[m] - 0.1))
    m = (0.4 <= x) & (x <= 0.6)
    q[m] = np.sqrt(1.0 - 100.0 * (x[m] - 0.5) ** 2)
    return q


def exact(t, x):
    return ic(periodic_wrap(x - t, -1.0, 1.0))


def make_build(p):
    def build(n):
        mesh = build_jittered_line_mesh(-1.0, 1.0, n, periodic=True, jitter=JITTER, seed=n)
        claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
        claw.set_initial_condition(ic)
        return TimeStepper(claw, RiemannSolver(claw, p=p), type="rk4", cfl=0.4)
    return build


if __name__ == "__main__":
    for p, label in ((1, "T2_unstructured"),):
        convergence_study(make_build(p), exact, END_TIME, LEVELS, name=label, out_dir=OUT, **ADAPT)
