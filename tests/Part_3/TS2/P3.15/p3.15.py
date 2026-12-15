import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import Euler
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T15: 1D Euler Equations, Shu-Osher Problem

Assumed interface: Euler(mesh, gamma=...) with q = [rho, rho v, rho E]; boundary conditions
given in primitive variables, (name, (rho_b, v_b, P_b)).
"""

# Coarsest passing output check: 250 -> 500 cells, |delta J|/|J| = 0.1637%.
mesh = build_1d_cartesian_mesh(np.linspace(-5.0, 5.0, 500 + 1))   # not periodic

CFL = 0.4
END_TIME = 1.8
GAMMA = 1.4
EPS = 0.2

# Left (post-shock) state, also prescribed at the left boundary
RHO_L, V_L, P_L = 27.0 / 7.0, 4.0 * np.sqrt(35.0) / 9.0, 31.0 / 3.0

def primitive_to_conservative(rho, v, P):
    return np.array([rho, rho * v, P / (GAMMA - 1.0) + 0.5 * rho * v * v])

def ic(x):
    left = x < -4.0
    rho = np.where(left, RHO_L, 1.0 + EPS * np.sin(5.0 * x))
    v = np.where(left, V_L, 0.0)
    P = np.where(left, P_L, 1.0)
    return primitive_to_conservative(rho, v, P)

claw = Euler(mesh, gamma=GAMMA)
claw.set_initial_condition(ic)

# Left: supersonic inflow with the post-shock state; right: wall (v = 0)
solver = RiemannSolver(claw, type="hll", p=2,
                       bc={1: ("supin", (RHO_L, [V_L], P_L)),
                           2: ("slipwall", None)})

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"),
                output_every=0,
                output_times=[0.5 * END_TIME, END_TIME])
