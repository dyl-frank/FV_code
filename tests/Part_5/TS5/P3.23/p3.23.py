import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import NavierStokes   # NOTE: not implemented in src/CLAW.py yet
from mesh import build_uniform_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T23: 2D Navier-Stokes Equations, Lid-Driven Cavity

Cartesian labels: 1 = left (x1 = 0), 2 = bottom (x2 = 0), 3 = right (x1 = 1), 4 = top/lid (x2 = 1).

Assumed interface: NavierStokes(mesh, gamma=..., mu=..., Pr=...) with
q = [rho, rho v1, rho v2, rho E]; ("stickwall", v_wall) is an adiabatic no-slip wall moving
with velocity v_wall.
"""

mesh = build_uniform_cartesian_mesh([0.0, 0.0], [1.0, 1.0], [80, 80]) 

CFL = 0.8
END_TIME = 60.0
GAMMA = 1.4
PR = 0.72
RHO_INF = 1.0
P_INF = 1.0 / GAMMA
V_LID = 0.1
L = 1.0

reynolds_numbers = [100, 1000]

def primitive_to_conservative(rho, v1, v2, P):
    return np.array([rho, rho * v1, rho * v2, P / (GAMMA - 1.0) + 0.5 * rho * (v1 * v1 + v2 * v2)])

ic = lambda x1, x2: primitive_to_conservative(RHO_INF * np.ones_like(x1), np.zeros_like(x1),
                                              np.zeros_like(x1), P_INF * np.ones_like(x1))

for re in reynolds_numbers:
    mu = RHO_INF * V_LID * L / re          # Re = rho U L / mu with U = v_lid

    claw = NavierStokes(mesh, gamma=GAMMA, mu=mu, Pr=PR)
    claw.set_initial_condition(ic)

    solver = RiemannSolver(claw, type="hll", p=2, slope_method="unlim_MUSCL",
                           bc={1: ("stickwall", [0.0, 0.0]),
                               2: ("stickwall", [0.0, 0.0]),
                               3: ("stickwall", [0.0, 0.0]),
                               4: ("stickwall", [V_LID, 0.0])})    # moving lid

    timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

    timestepper.run(T_end=END_TIME,
                    output_dir=Path(f"./output.RE.{re}"),
                    output_every=500,
                    output_times=[k * END_TIME / 5.0 for k in range(1, 6)])
