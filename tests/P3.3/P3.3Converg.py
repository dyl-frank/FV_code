"""T3 order-of-accuracy study: 1D linear advection, spatially varying velocity (TS1, smooth).

beta(x) = 1 + sin^2(2 pi x) / 2,  q0(x) = sin(2 pi x),  periodic on (0, 1),  T = 1.

Exact solution (method of characteristics) of the conservative form q_t + (beta q)_x = 0:
w = beta q is constant along dx/dt = beta(x), so
    q(x, t) = q0(X0) beta(X0) / beta(x),
where X0 is the foot of the characteristic through (x, t), found by integrating
dx/dt = beta(x) backward from t to 0 with RK4 (error ~1e-12, far below the FV error).

Run from anywhere:  python tests/P3.3/P3.3Converg.py
Writes tables and plots to tests/P3.3/convergence/.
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

END_TIME = 1.0
LEVELS = [25, 50, 100]          # starting levels; refined further until the order settles
ADAPT = dict(order_tol=0.05, max_levels=8, max_ncells=6400)
OUT = Path(__file__).resolve().parent / "convergence"


def beta(x):
    return 1.0 + 0.5 * np.sin(2.0 * np.pi * x) ** 2


def ic(x):
    return np.sin(2.0 * np.pi * x)


def foot_of_characteristic(x, t, nsteps=2000):
    """Integrate dx/dt = beta(x) backward from time t to 0 (RK4)."""
    X = np.array(x, dtype=float)
    h = -t / nsteps
    for _ in range(nsteps):
        k1 = beta(X)
        k2 = beta(X + 0.5 * h * k1)
        k3 = beta(X + 0.5 * h * k2)
        k4 = beta(X + h * k3)
        X = X + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return X


def exact(t, x):
    X0 = foot_of_characteristic(x, t)
    return ic(periodic_wrap(X0, 0.0, 1.0)) * beta(X0) / beta(x)


def make_build(p):
    def build(n):
        mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, n + 1), periodic=True)
        claw = LinearAdvectionDiffusion(mesh, beta=[beta(mesh.cell_centers[0])])
        claw.set_initial_condition(ic)
        return TimeStepper(claw, RiemannSolver(claw, p=p), type="rk4", cfl=0.4)
    return build


if __name__ == "__main__":
    for p, label in ((1, "T3_first_order"), (2, "T3_minmod")):
        convergence_study(make_build(p), exact, END_TIME, LEVELS,
                          name=label, out_dir=OUT, **ADAPT, expected_order=p)
