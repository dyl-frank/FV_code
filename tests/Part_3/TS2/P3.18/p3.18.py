import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import Euler
from mesh import build_cartesian_mesh, build_unstructured_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T18: 2D Euler Equations, Woodward-Colella Forward-Facing Step

Domain: [0, 3] x [0, 1] minus the step [0.6, 3] x [0, 0.2], meshed with squares of side H.
Boundary labels: 1 = supersonic inflow (x = 0), 2 = supersonic outflow (x = 3), 3 = slip wall.

Assumed interface: Euler(mesh, gamma=...) with q = [rho, rho v1, rho v2, rho E]; boundary
conditions given in primitive variables, (name, (rho_b, v_b, P_b)) or (name, None).
"""

# Coarsest passing output check: h=1/40 -> 1/80, |delta J|/|J| = 0.5097%.
# The relative L1 field change on this pair is still 3.2354%.
H = 1.0 / 80.0
STEP_X, STEP_Y = 0.6, 0.2

def build_step_mesh(h):
    """Quads on the rectangle, with the cells inside the step removed."""
    box = build_cartesian_mesh([np.linspace(0.0, 3.0, int(round(3.0 / h)) + 1),
                                np.linspace(0.0, 1.0, int(round(1.0 / h)) + 1)])
    xc = box.cell_centers
    keep = ~((xc[0] > STEP_X) & (xc[1] < STEP_Y))

    def label(face):                      # face: (2, nodes_per_face) node coordinates
        tol = 1e-9
        if np.all(np.abs(face[0]) < tol):
            return 1                      # inflow
        if np.all(np.abs(face[0] - 3.0) < tol):
            return 2                      # outflow
        return 3                          # walls: bottom, step, top

    mesh = build_unstructured_mesh("hcube", box.node_coords, box.cell_nodes[:, keep], label)
    # Removing cells preserves axis alignment, but not a rectangular grid_shape.
    mesh.cartesian_axes = True
    return mesh

mesh = build_step_mesh(H)
assert mesh.cartesian_axes, "P3.18 requires Cartesian reconstruction"

CFL = 0.4
END_TIME = 3.0
GAMMA = 1.4

# Freestream: rho = 1.4, P = 1, M = 3, c = sqrt(gamma P / rho) = 1
RHO_INF, P_INF, M_INF = 1.4, 1.0, 3.0
C_INF = np.sqrt(GAMMA * P_INF / RHO_INF)
V_INF = [M_INF * C_INF, 0.0]

def primitive_to_conservative(rho, v1, v2, P):
    return np.array([rho, rho * v1, rho * v2, P / (GAMMA - 1.0) + 0.5 * rho * (v1 * v1 + v2 * v2)])

ic = lambda x1, x2: primitive_to_conservative(RHO_INF * np.ones_like(x1), V_INF[0] * np.ones_like(x1),
                                              np.zeros_like(x1), P_INF * np.ones_like(x1))

claw = Euler(mesh, gamma=GAMMA)
claw.set_initial_condition(ic)

solver = RiemannSolver(claw, type="hll", p=2,
                       bc={1: ("supin", (RHO_INF, V_INF, P_INF)),
                           2: ("supout", None),
                           3: ("slipwall", None)})

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path(__file__).resolve().parent / "output",
                checkpoint=True,
                output_every=10,
                output_times=[0.1 * END_TIME, 0.25 * END_TIME, 0.5 * END_TIME, END_TIME])
