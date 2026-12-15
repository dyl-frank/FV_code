"""T4 order-of-accuracy study: 2D linear advection, constant velocity, Gaussian pulse (TS1, smooth).

beta = (1, 1)/sqrt(2), q0 = exp(-(x1^2 + x2^2)/2), periodic on (-3, 3)^2, T = 6 sqrt(2)
(one full period in each direction). First order only: Reconstruct.reconstruct (p = 2)
is one-dimensional for now.

Run from anywhere:  python tests/P3.4/P3.4Converg.py
Writes tables and plots to tests/P3.4/convergence/.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "post_processing_utilities"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_uniform_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper
from convergence import convergence_study, periodic_wrap

END_TIME = 6.0 * np.sqrt(2.0)
BETA = np.array([1.0, 1.0]) / np.sqrt(2.0)
LEVELS = [20, 40, 80]          # starting levels; refined further until the order settles
ADAPT = dict(order_tol=0.05, max_levels=8, max_ncells=320 * 320)
OUT = Path(__file__).resolve().parent / "convergence"


def ic(x1, x2):
    return np.exp(-0.5 * (x1 ** 2 + x2 ** 2))


def exact(t, x1, x2):
    return ic(periodic_wrap(x1 - BETA[0] * t, -3.0, 3.0), periodic_wrap(x2 - BETA[1] * t, -3.0, 3.0))


def build(n):
    mesh = build_uniform_cartesian_mesh([-3.0, -3.0], [3.0, 3.0], [n, n], periodic=True)
    claw = LinearAdvectionDiffusion(mesh, beta=BETA[:, None])
    claw.set_initial_condition(ic)
    return TimeStepper(claw, RiemannSolver(claw, p=1), type="rk4", cfl=0.4)


if __name__ == "__main__":
    convergence_study(build, exact, END_TIME, LEVELS, name="T4_first_order", out_dir=OUT, **ADAPT,
                      expected_order=1)
