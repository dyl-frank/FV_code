"""T16 order-of-accuracy study: 2D Euler equations, isentropic vortex (TS1, smooth).

NOTE: needs an Euler class in src/CLAW.py, assumed to be Euler(mesh, gamma=...) with
conservative variables q = [rho, rho v_1, rho v_2, rho E] (same assumption as p3.16.py).

Domain (0, 20) x (0, 14), periodic, T = 5 sqrt(5); the exact solution is eqs. (61)-(62),
with distances to the vortex center measured to the nearest periodic image (consistent
with the periodic initial condition). Level n means n x (0.7 n) cells, so cells are square.
First order only: Reconstruct.reconstruct (p = 2) is one-dimensional for now.

dt/h is fixed explicitly (Remark 13): eq. (73) with the freestream speeds |v_k| + c.
Expect the finest level to take several minutes.

Run from anywhere:  python tests/p3.16/P3.16Converg.py
Writes tables and plots to tests/p3.16/convergence/.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "post_processing_utilities"))
from CLAW import Euler          # NOTE: Euler class not implemented in src/CLAW.py yet
from mesh import build_uniform_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper
from convergence import convergence_study

GAMMA = 1.4
END_TIME = 5.0 * np.sqrt(5.0)
LX, LY = 20.0, 14.0
LEVELS = [40, 80, 160]          # starting levels; refined further until the order settles
ADAPT = dict(order_tol=0.05, max_levels=8, max_ncells=320 * 224)
OUT = Path(__file__).resolve().parent / "convergence"

# Freestream (rho_inf = 1, M_inf = 0.5, P_inf = rho_inf / (gamma M_inf^2), theta = atan(1/2))
RHO_INF = 1.0
M_INF = 0.5
P_INF = RHO_INF / (GAMMA * M_INF ** 2)
C_INF = np.sqrt(GAMMA * P_INF / RHO_INF)
V_INF = M_INF * C_INF
THETA = np.arctan(0.5)
VBAR = V_INF * np.array([np.cos(THETA), np.sin(THETA)])

# Vortex parameters
XBAR = np.array([5.0, 5.0])
RC = 1.5
EPS = 0.3


def exact(t, x1, x2):
    """Eqs. (61)-(62) in conservative variables, shape (4, npts), nearest periodic image."""
    dx1 = (x1 - XBAR[0] - VBAR[0] * t + 0.5 * LX) % LX - 0.5 * LX
    dx2 = (x2 - XBAR[1] - VBAR[1] * t + 0.5 * LY) % LY - 0.5 * LY
    f = (1.0 - dx1 ** 2 - dx2 ** 2) / RC ** 2
    base = 1.0 - EPS ** 2 * (GAMMA - 1.0) * M_INF ** 2 / (8.0 * np.pi ** 2) * np.exp(f)
    rho = RHO_INF * base ** (1.0 / (GAMMA - 1.0))
    v1 = V_INF * (np.cos(THETA) - EPS * dx2 / (2.0 * np.pi * RC) * np.exp(0.5 * f))
    v2 = V_INF * (np.sin(THETA) + EPS * dx1 / (2.0 * np.pi * RC) * np.exp(0.5 * f))
    P = P_INF * base ** (GAMMA / (GAMMA - 1.0))
    return np.array([rho, rho * v1, rho * v2, P / (GAMMA - 1.0) + 0.5 * rho * (v1 ** 2 + v2 ** 2)])


# eq. (73) on square cells: dt = cfl h / sum_k (|v_k| + c), with a 5% margin for the vortex
DT_OVER_H = 0.4 / (1.05 * (np.abs(VBAR).sum() + 2.0 * C_INF))


def build(n):
    mesh = build_uniform_cartesian_mesh([0.0, 0.0], [LX, LY], [n, int(round(0.7 * n))], periodic=True)
    claw = Euler(mesh, gamma=GAMMA)
    claw.set_initial_condition(lambda x1, x2: exact(0.0, x1, x2))
    return TimeStepper(claw, RiemannSolver(claw, type="hll", p=1), type="rk4", cfl=0.4)


if __name__ == "__main__":
    convergence_study(build, exact, END_TIME, LEVELS, name="T16_first_order", out_dir=OUT, **ADAPT,
                      dt_over_h=DT_OVER_H, expected_order=1,
                      var_names=["rho", "rho_v1", "rho_v2", "rho_E"])
