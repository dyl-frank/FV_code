"""T2 order-of-accuracy study: 1D linear advection, discontinuous wave (TS1, non-smooth).

Run from anywhere:  python tests/P3.2/P3.2Converg.py
Writes tables and plots to tests/P3.2/convergence/.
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
from convergence import convergence_study, periodic_wrap

END_TIME = 2.0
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
        mesh = build_1d_cartesian_mesh(np.linspace(-1.0, 1.0, n + 1), periodic=True)
        claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
        claw.set_initial_condition(ic)
        return TimeStepper(claw, RiemannSolver(claw, p=p), type="rk4", cfl=0.4)
    return build


if __name__ == "__main__":
    for p, label in ((1, "T2_first_order"), (2, "T2_minmod")):
        convergence_study(make_build(p), exact, END_TIME, LEVELS, name=label, out_dir=OUT, **ADAPT)
