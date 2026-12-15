import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import Euler
from mesh import build_uniform_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T19: 2D Euler Equations, Model Implosion

Assumed interface: Euler(mesh, gamma=...) with q = [rho, rho v1, rho v2, rho E]; boundary
conditions given in primitive variables, (name, (rho_b, v_b, P_b)) or (name, None).
"""

# Coarsest passing output check: 800^2 -> 1600^2 cells, |delta J|/|J| = 0.7387%.
mesh = build_uniform_cartesian_mesh([0.0, 0.0], [0.3, 0.3], [1600, 1600])   # not periodic

CFL = 0.4
END_TIME = 1.0
GAMMA = 1.4

RHO_IN, P_IN = 0.125, 0.14      # inside D = {x1 + x2 <= 0.15}
RHO_OUT, P_OUT = 1.0, 1.0

def primitive_to_conservative(rho, v1, v2, P):
    return np.array([rho, rho * v1, rho * v2, P / (GAMMA - 1.0) + 0.5 * rho * (v1 * v1 + v2 * v2)])

def ic(x1, x2):
    inside = x1 + x2 <= 0.15
    zero = np.zeros_like(x1)
    return primitive_to_conservative(np.where(inside, RHO_IN, RHO_OUT), zero, zero,
                                     np.where(inside, P_IN, P_OUT))

claw = Euler(mesh, gamma=GAMMA)
claw.set_initial_condition(ic)

# Walls on all four sides
solver = RiemannSolver(claw, type="hll", p=2, bc={k: ("slipwall", None) for k in (1, 2, 3, 4)})

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"),
                output_every=0,
                output_times=[0.25 * END_TIME, 0.5 * END_TIME, 0.75 * END_TIME, END_TIME])
