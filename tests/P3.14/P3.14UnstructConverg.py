"""T14 order-of-accuracy study on an UNSTRUCTURED (non-uniform) 1D mesh (Part 4, item 3).

Same problem, exact solution and refinement settings as P3.14Converg.py, first order only
(the minmod reconstruction is Cartesian-only). Mesh: mesh.build_jittered_line_mesh, n line
"simp" cells whose interior nodes are moved randomly by up to JITTER/2 of the cell size, so
cell sizes vary from cell to cell and the run goes through the simplex (unstructured) code
path. The error uses the exact solution at the cell centroids (midpoint rule, O(h^2)).
Writes T14_unstructured_* next to the Cartesian results.

--- original description ---
T14 order-of-accuracy study: 1D Euler equations, Sod shock tube (TS1, non-smooth).

NOTE: needs an Euler class in src/CLAW.py, assumed to be Euler(mesh, gamma=...) with
conservative variables q = [rho, rho v, rho E] (same assumption as p3.14.py).

Exact solution: the exact Riemann solution (Toro, ch. 4). The star pressure p* solves
f_L(p*) + f_R(p*) + (u_R - u_L) = 0, here to machine precision with brentq. For Sod the
waves are a left rarefaction, a contact at u*, and a right shock.

dt/h is fixed explicitly (Remark 13) with the maximum |u| + c of the exact solution.

Run from anywhere:  python tests/P3.14/P3.14UnstructConverg.py
Writes tables and plots to tests/P3.14/convergence/.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "post_processing_utilities"))
from CLAW import Euler
from mesh import build_jittered_line_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper
from convergence import convergence_study

GAMMA = 1.4
END_TIME = 0.2
X0 = 0.5
JITTER = 0.2                    # node displacement, fraction of the cell size
LEVELS = [100, 200, 400]          # starting levels; refined further until the order settles
ADAPT = dict(order_tol=0.05, max_levels=8, max_ncells=12800)
OUT = Path(__file__).resolve().parent / "convergence"

RHO_L, U_L, P_L = 1.0, 0.0, 1.0
RHO_R, U_R, P_R = 0.125, 0.0, 0.1


# ---------------------------------------------------------------- exact Riemann solution
def _f_K(p, rho_K, p_K):
    """Toro's pressure function for one side: shock if p > p_K, rarefaction otherwise."""
    c_K = np.sqrt(GAMMA * p_K / rho_K)
    if p > p_K:
        A, B = 2.0 / ((GAMMA + 1.0) * rho_K), (GAMMA - 1.0) / (GAMMA + 1.0) * p_K
        return (p - p_K) * np.sqrt(A / (p + B))
    return 2.0 * c_K / (GAMMA - 1.0) * ((p / p_K) ** ((GAMMA - 1.0) / (2.0 * GAMMA)) - 1.0)


C_L = np.sqrt(GAMMA * P_L / RHO_L)
C_R = np.sqrt(GAMMA * P_R / RHO_R)
P_STAR = brentq(lambda p: _f_K(p, RHO_L, P_L) + _f_K(p, RHO_R, P_R) + (U_R - U_L), 1e-10, 10.0,
                xtol=1e-15)
U_STAR = 0.5 * (U_L + U_R) + 0.5 * (_f_K(P_STAR, RHO_R, P_R) - _f_K(P_STAR, RHO_L, P_L))
assert P_R < P_STAR < P_L, "sampling below assumes a left rarefaction and a right shock"

RHO_STAR_L = RHO_L * (P_STAR / P_L) ** (1.0 / GAMMA)                        # isentropic
C_STAR_L = np.sqrt(GAMMA * P_STAR / RHO_STAR_L)
g1 = (GAMMA - 1.0) / (GAMMA + 1.0)
RHO_STAR_R = RHO_R * (P_STAR / P_R + g1) / (g1 * P_STAR / P_R + 1.0)          # Rankine-Hugoniot
HEAD, TAIL = U_L - C_L, U_STAR - C_STAR_L                                   # rarefaction fan
S_SHOCK = U_R + C_R * np.sqrt((GAMMA + 1.0) / (2.0 * GAMMA) * P_STAR / P_R
                              + (GAMMA - 1.0) / (2.0 * GAMMA))


def exact_primitive(t, x):
    """(rho, u, P) at (x, t)."""
    x = np.asarray(x, dtype=float)
    if t == 0.0:
        left = x < X0
        return (np.where(left, RHO_L, RHO_R), np.where(left, U_L, U_R), np.where(left, P_L, P_R))
    xi = (x - X0) / t
    c_fan = 2.0 / (GAMMA + 1.0) * (C_L + 0.5 * (GAMMA - 1.0) * (U_L - xi))
    u_fan = 2.0 / (GAMMA + 1.0) * (C_L + 0.5 * (GAMMA - 1.0) * U_L + xi)
    regions = [xi <= HEAD, xi <= TAIL, xi <= U_STAR, xi <= S_SHOCK]
    rho = np.select(regions, [RHO_L, RHO_L * (c_fan / C_L) ** (2.0 / (GAMMA - 1.0)),
                              RHO_STAR_L, RHO_STAR_R], default=RHO_R)
    u = np.select(regions, [U_L, u_fan, U_STAR, U_STAR], default=U_R)
    P = np.select(regions, [P_L, P_L * (c_fan / C_L) ** (2.0 * GAMMA / (GAMMA - 1.0)),
                            P_STAR, P_STAR], default=P_R)
    return rho, u, P


def exact(t, x):
    rho, u, P = exact_primitive(t, x)
    return np.array([rho, rho * u, P / (GAMMA - 1.0) + 0.5 * rho * u * u])


def ic(x):
    return exact(0.0, x)


# max |u| + c of the exact solution over (0, T) (self-similar: sample one time)
_xs = np.linspace(0.0, 1.0, 20001)
_rho, _u, _P = exact_primitive(END_TIME, _xs)
MAX_SPEED = float(np.max(np.abs(_u) + np.sqrt(GAMMA * _P / _rho)))


def make_build(p):
    def build(n):
        mesh = build_jittered_line_mesh(0.0, 1.0, n, jitter=JITTER, seed=n)
        claw = Euler(mesh, gamma=GAMMA)
        claw.set_initial_condition(ic)
        return TimeStepper(claw, RiemannSolver(claw, type="hll", p=p), type="rk4", cfl=0.4)
    return build


if __name__ == "__main__":
    print(f"p* = {P_STAR:.8f}, u* = {U_STAR:.8f}, rho*_L = {RHO_STAR_L:.8f}, "
          f"rho*_R = {RHO_STAR_R:.8f}, shock speed = {S_SHOCK:.8f}, max |u|+c = {MAX_SPEED:.4f}")
    for p, label in ((1, "T14_unstructured"),):
        convergence_study(make_build(p), exact, END_TIME, LEVELS, name=label, out_dir=OUT, **ADAPT,
                          dt_over_h=0.4 / MAX_SPEED, var_names=["rho", "rho_v", "rho_E"])
