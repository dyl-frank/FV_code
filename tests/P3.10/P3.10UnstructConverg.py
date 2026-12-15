"""T10 order-of-accuracy study on an UNSTRUCTURED (non-uniform) 1D mesh (Part 4, item 3).

Same problem, exact solution and refinement settings as P3.10Converg.py, first order only
(the minmod reconstruction is Cartesian-only). Mesh: mesh.build_jittered_line_mesh, n line
"simp" cells whose interior nodes are moved randomly by up to JITTER/2 of the cell size, so
cell sizes vary from cell to cell and the run goes through the simplex (unstructured) code
path. The error uses the exact solution at the cell centroids (midpoint rule, O(h^2)).
Writes T10_unstructured_* next to the Cartesian results.

--- original description ---
T10 order-of-accuracy study: 1D shallow water dam break (TS1, non-smooth).

g = 1, flat bed (h = 0), eta0 = 3 for x < 0 and 1 for x > 0, v0 = 0, on (-5, 5), T = 2.
The waves never reach the boundary, so free outflow (the solver default) is used.

Exact solution: the dam-break Riemann problem (left rarefaction, right shock). With depth H
and c = sqrt(g H), the middle state (H_m, u_m) satisfies
    u_m = 2 (c_L - c_m)                                   (rarefaction, Riemann invariant)
    u_m = (H_m - H_R) sqrt(g/2 (1/H_m + 1/H_R))           (shock, Rankine-Hugoniot)
and the shock moves at s = H_m u_m / (H_m - H_R). Inside the fan -c_L < x/t < u_m - c_m:
    u = 2 (c_L + x/t) / 3,   c = (2 c_L - x/t) / 3.
The code's conserved variables are q = [g H, g H v] (rho = g H).

dt/h is fixed explicitly (Remark 13) with the maximum wave speed of the exact solution.

Run from anywhere:  python tests/P3.10/P3.10UnstructConverg.py
Writes tables and plots to tests/P3.10/convergence/.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "post_processing_utilities"))
from CLAW import ShallowWater
from mesh import build_jittered_line_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper
from convergence import convergence_study

G = 1.0
H_L, H_R = 3.0, 1.0
END_TIME = 2.0
JITTER = 0.2                    # node displacement, fraction of the cell size
LEVELS = [100, 200, 400]          # starting levels; refined further until the order settles
ADAPT = dict(order_tol=0.05, max_levels=8, max_ncells=12800)
OUT = Path(__file__).resolve().parent / "convergence"

C_L = np.sqrt(G * H_L)
H_M = brentq(lambda H: 2.0 * (C_L - np.sqrt(G * H))
             - (H - H_R) * np.sqrt(0.5 * G * (1.0 / H + 1.0 / H_R)), H_R, H_L)
C_M = np.sqrt(G * H_M)
U_M = 2.0 * (C_L - C_M)
S_SHOCK = H_M * U_M / (H_M - H_R)
MAX_SPEED = max(C_L, U_M + C_M, S_SHOCK)


def eta0(x):
    return np.where(x < 0.0, H_L, H_R)


def exact(t, x):
    if t == 0.0:
        H, u = eta0(x), np.zeros_like(x)
    else:
        xi = x / t
        fan = (xi > -C_L) & (xi < U_M - C_M)
        H = np.select([xi <= -C_L, fan, xi < S_SHOCK],
                      [H_L, (2.0 * C_L - xi) ** 2 / (9.0 * G), H_M], default=H_R)
        u = np.select([xi <= -C_L, fan, xi < S_SHOCK],
                      [0.0, 2.0 * (C_L + xi) / 3.0, U_M], default=0.0)
    return np.array([G * H, G * H * u])


def make_build(p):
    def build(n):
        mesh = build_jittered_line_mesh(-5.0, 5.0, n, jitter=JITTER, seed=n)
        claw = ShallowWater(mesh, grav=G)
        claw.set_state(eta0, 0.0, 0.0)
        return TimeStepper(claw, RiemannSolver(claw, type="hll", p=p), type="rk4", cfl=0.4)
    return build


if __name__ == "__main__":
    print(f"middle state H_m = {H_M:.6f}, u_m = {U_M:.6f}, shock speed = {S_SHOCK:.6f}")
    for p, label in ((1, "T10_unstructured"),):
        convergence_study(make_build(p), exact, END_TIME, LEVELS, name=label, out_dir=OUT, **ADAPT,
                          dt_over_h=0.4 / MAX_SPEED)
