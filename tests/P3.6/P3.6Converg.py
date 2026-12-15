"""T6 order-of-accuracy study: 1D linear advection-diffusion, boundary layer (TS4).

beta = 1, q(0) = 0, q(1) = 1, q0(x) = x, nu in {1e-2, 1e-1, 1}. Marched in time to steady
state, where the exact solution is
    q(x) = (exp(x / nu) - 1) / (exp(1 / nu) - 1)      (written overflow-safe below).
END_TIMES are chosen so the slowest transient has decayed far below the discretization error.
Levels are chosen per nu so the boundary layer (thickness ~ nu) is resolved on the finer
levels while the explicit (diffusive) time step stays affordable.

Run from anywhere:  python tests/P3.6/P3.6Converg.py
Writes tables and plots to tests/P3.6/convergence/.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "post_processing_utilities"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper
from convergence import convergence_study

OUT = Path(__file__).resolve().parent / "convergence"
CASES = {            # nu: (starting levels, end time, max cells)
    1.0e-2: ([50, 100, 200], 4.0, 800),
    1.0e-1: ([20, 40, 80], 8.0, 320),
    1.0e+0: ([10, 20, 40], 3.0, 160),
}
# Refine until the observed order changes by < ORDER_TOL; the diffusive time step makes
# each level ~8x the previous, so the cell caps are tight.
ORDER_TOL = 0.05


def make_exact(nu):
    def exact(t, x):
        # (e^{x/nu} - 1)/(e^{1/nu} - 1) = e^{(x-1)/nu} (1 - e^{-x/nu}) / (1 - e^{-1/nu})
        return np.exp((x - 1.0) / nu) * (-np.expm1(-x / nu)) / (-np.expm1(-1.0 / nu))
    return exact


def make_build(nu, p):
    def build(n):
        mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, n + 1))
        claw = LinearAdvectionDiffusion(mesh, beta=[1.0], nu=nu)
        claw.set_initial_condition(lambda x: x)
        solver = RiemannSolver(claw, bc={1: ("dbc", 0.0), 2: ("dbc", 1.0)}, p=p)
        return TimeStepper(claw, solver, type="rk4", cfl=0.4)
    return build


if __name__ == "__main__":
    for nu, (levels, T, max_cells) in CASES.items():
        for p, scheme in ((1, "first_order"), (2, "minmod")):
            convergence_study(make_build(nu, p), make_exact(nu), T, levels,
                              name=f"T6_nu{nu:.0e}_{scheme}", out_dir=OUT, expected_order=p,
                              order_tol=ORDER_TOL, max_ncells=max_cells)
