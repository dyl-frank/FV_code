"""T1 order-of-accuracy study on an UNSTRUCTURED (non-uniform) 1D mesh (Part 4, item 3).

Same problem, exact solution and refinement settings as P3.1Converg.py, first order only
(the minmod reconstruction is Cartesian-only). Mesh: mesh.build_jittered_line_mesh, n line
"simp" cells whose interior nodes are moved randomly by up to JITTER/2 of the cell size, so
cell sizes vary from cell to cell and the run goes through the simplex (unstructured) code
path. The error uses the exact solution at the cell centroids (midpoint rule, O(h^2)).
Writes T1_unstructured_* next to the Cartesian results.

--- original description ---
T1 order-of-accuracy study (Section 5.2 item 3)."""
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

END_TIME = 1.0
JITTER = 0.2                    # node displacement, fraction of the cell size
LEVELS = [25, 50, 100]          # starting levels; refined further until the order settles
ADAPT = dict(order_tol=0.05, max_levels=8, max_ncells=6400)
OUT = Path(__file__).resolve().parent / "convergence"


def make_build(p):
    def build(n):
        mesh = build_jittered_line_mesh(0.0, 1.0, n, periodic=True, jitter=JITTER, seed=n)
        claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
        claw.set_initial_condition(lambda x: np.sin(2.0 * np.pi * x))
        return TimeStepper(claw, RiemannSolver(claw, p=p), type="rk4", cfl=0.4)
    return build


def exact(t, x):
    return np.sin(2.0 * np.pi * periodic_wrap(x - t, 0.0, 1.0))


if __name__ == "__main__":
    for p, label in ((1, "T1_unstructured"),):
        convergence_study(make_build(p), exact, END_TIME, LEVELS,
                          name=label, out_dir=OUT, **ADAPT, expected_order=p)
