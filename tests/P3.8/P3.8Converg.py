"""T8 order-of-accuracy study: inviscid Burgers', discontinuous wave (TS1, non-smooth).

q0 = 1 on [-0.2, 0.2], 0 elsewhere, on (-1, 1). Per Remark 11 the error is measured at
t = t*/2 = 0.4 against the exact solution (eq. 53, valid for t <= t* = 0.8): a rarefaction
from x = -0.2 and a shock at x = 0.2 + t/2. The waves never reach the boundary, so the
domain is taken periodic.

The wave speed depends on the solution, so dt/h is fixed explicitly (Remark 13):
dt = 0.4 h, i.e. CFL 0.4 with the maximum speed |q| = 1.

Run from anywhere:  python tests/P3.8/P3.8Converg.py
Writes tables and plots to tests/P3.8/convergence/.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "post_processing_utilities"))
from CLAW import Burgers
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper
from convergence import convergence_study

T_STAR = 0.8
END_TIME = 0.5 * T_STAR
LEVELS = [100, 200, 400]          # starting levels; refined further until the order settles
ADAPT = dict(order_tol=0.05, max_levels=8, max_ncells=12800)
OUT = Path(__file__).resolve().parent / "convergence"


def ic(x):
    return np.where((-0.2 <= x) & (x <= 0.2), 1.0, 0.0)


def exact(t, x):
    """Eq. (53), t <= t*."""
    if t == 0.0:
        return ic(x)
    return np.select([x <= -0.2, x <= -0.2 + t, x <= 0.2 + 0.5 * t],
                     [0.0, (x + 0.2) / t, 1.0], default=0.0)


def make_build(p):
    def build(n):
        mesh = build_1d_cartesian_mesh(np.linspace(-1.0, 1.0, n + 1), periodic=True)
        claw = Burgers(mesh)
        claw.set_initial_condition(ic)
        return TimeStepper(claw, RiemannSolver(claw, p=p), type="rk4", cfl=0.4)
    return build


if __name__ == "__main__":
    for p, label in ((1, "T8_first_order"), (2, "T8_minmod")):
        convergence_study(make_build(p), exact, END_TIME, LEVELS, name=label, out_dir=OUT, **ADAPT,
                          dt_over_h=0.4)
