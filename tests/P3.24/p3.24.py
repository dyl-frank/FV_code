import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from CLAW import NavierStokes   # NOTE: not implemented in src/CLAW.py yet
from mesh import build_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T24: 2D Navier-Stokes Equations, Laminar Flow over a Flat Plate (steady state)

Domain [-0.25, 1] x [0, 0.25]; the grid is compressed toward x2 = 0 (Remark 10).
Boundary labels: 1 = subsonic inflow (x1 = -0.25), 2 = symmetry slip wall (x2 = 0, x1 < 0),
3 = adiabatic no-slip plate (x2 = 0, x1 >= 0), 4 = subsonic outflow (x1 = 1 and x2 = 0.25).

Assumed interface: NavierStokes(mesh, gamma=..., mu=..., Pr=...) with
q = [rho, rho v1, rho v2, rho E]; boundary conditions in primitive variables,
(name, (rho_b, v_b, P_b)) (each condition uses what it prescribes: subin rho and v,
subout P), ("slipwall", None), ("stickwall", v_wall).
"""

NX, NY = 40, 79                  # cells (the reference grid has 41 x 80 nodes)
STRETCH = 3.0                    # larger -> more cells near the plate

x_edges = np.linspace(-0.25, 1.0, NX + 1)
s = np.linspace(0.0, 1.0, NY + 1)
y_edges = 0.25 * np.expm1(STRETCH * s) / np.expm1(STRETCH)       # geometric clustering at y = 0

def label(face):                 # face: (2, nodes_per_face) node coordinates
    tol = 1e-12
    if np.all(np.abs(face[0] + 0.25) < tol):
        return 1                 # inflow
    if np.all(np.abs(face[1]) < tol):
        return 2 if np.all(face[0] <= 0.0 + tol) else 3          # symmetry / plate
    return 4                     # outflow (right and top)

mesh = build_cartesian_mesh([x_edges, y_edges], boundary_labels=label)

CFL = 0.4
END_TIME = 40.0                  # marched to steady state (~10 flow-through times)
GAMMA = 1.4
PR = 0.72
RHO_INF = 1.0
P_INF = 1.0 / GAMMA
M_INF = 0.3
C_INF = np.sqrt(GAMMA * P_INF / RHO_INF)        # = 1
V_INF = [M_INF * C_INF, 0.0]
L = 1.0                          # plate length

reynolds_numbers = [1000, 10000]

def primitive_to_conservative(rho, v1, v2, P):
    return np.array([rho, rho * v1, rho * v2, P / (GAMMA - 1.0) + 0.5 * rho * (v1 * v1 + v2 * v2)])

ic = lambda x1, x2: primitive_to_conservative(RHO_INF * np.ones_like(x1), V_INF[0] * np.ones_like(x1),
                                              np.zeros_like(x1), P_INF * np.ones_like(x1))

for re in reynolds_numbers:
    mu = RHO_INF * V_INF[0] * L / re

    claw = NavierStokes(mesh, gamma=GAMMA, mu=mu, Pr=PR)
    claw.set_initial_condition(ic)

    solver = RiemannSolver(claw, type="hll",
                           bc={1: ("subin", (RHO_INF, V_INF, P_INF)),
                               2: ("slipwall", None),
                               3: ("stickwall", [0.0, 0.0]),
                               4: ("subout", (RHO_INF, V_INF, P_INF))})

    timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

    timestepper.run(T_end=END_TIME,
                    output_dir=Path(f"./output.RE.{re}"),
                    output_every=2000)
