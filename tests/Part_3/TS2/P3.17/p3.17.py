import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import Euler
from mesh import build_uniform_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T17: 2D Euler Equations, Riemann Problem (four quadrants)

Assumed interface: Euler(mesh, gamma=...) with q = [rho, rho v1, rho v2, rho E]; boundary
conditions given in primitive variables, (name, (rho_b, v_b, P_b)) or (name, None).
"""

# Coarsest passing output check: 50^2 -> 100^2 cells, |delta J|/|J| = 0.4717%.
# The relative L1 field change on this pair is still 1.1100%.
mesh = build_uniform_cartesian_mesh([0.0, 0.0], [1.0, 1.0], [100, 100])   # not periodic

CFL = 0.4
END_TIME = 0.25
GAMMA = 1.4

def primitive_to_conservative(rho, v1, v2, P):
    return np.array([rho, rho * v1, rho * v2, P / (GAMMA - 1.0) + 0.5 * rho * (v1 * v1 + v2 * v2)])

def ic(x1, x2):
    q1 = (x1 >= 0.5) & (x2 >= 0.5)
    q2 = (x1 < 0.5) & (x2 >= 0.5)
    q3 = (x1 < 0.5) & (x2 < 0.5)
    q4 = (x1 >= 0.5) & (x2 < 0.5)
    rho = np.where(q1 | q3, 1.1, 0.5065)
    P = np.where(q1 | q3, 1.1, 0.35)
    v1 = np.select([q1, q2, q3, q4], [0.0, 0.8939, 0.8939, 0.0])
    v2 = np.select([q1, q2, q3, q4], [0.0, 0.0, 0.8939, 0.8939])
    return primitive_to_conservative(rho, v1, v2, P)

claw = Euler(mesh, gamma=GAMMA)
claw.set_initial_condition(ic)

# Outflow on all four sides
solver = RiemannSolver(claw, type="hll", p=2, bc={k: ("supout", None) for k in (1, 2, 3, 4)})

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"),
                output_every=0,
                output_times=[0.25 * END_TIME, 0.5 * END_TIME, 0.75 * END_TIME, END_TIME])
