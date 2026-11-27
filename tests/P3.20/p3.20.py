import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "base" / "mesh_generation"))
from CLAW import Euler          # NOTE: Euler class not implemented in src/CLAW.py yet
from convert_cfdedu_mesh import read_cfdedu_simplex_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T20: 2D Euler Equations, Subsonic and Transonic Flow over NACA0012 (steady state)

Mesh: the provided cfdedu meshes, upper half-domain with far field radius R = 5
(nacasym0cfg1, nref 0..5; nref 5 = 15682 triangles is the reference mesh in Figure 14).
Boundary labels: 1 = symmetry line (y = 0), 2 = airfoil, 3 = far field.

Assumed interface: Euler(mesh, gamma=...) with q = [rho, rho v1, rho v2, rho E]; boundary
conditions given in primitive variables, (name, (rho_b, v_b, P_b)) or (name, None).
"""

NREF = 5
mesh = read_cfdedu_simplex_mesh(ROOT / "cfdedu_py" / "mesh" / "meshes" / f"nacasym0cfg1-simp-nref{NREF}p1.mat")

CFL = 0.4
END_TIME = 50.0          # marched to steady state
GAMMA = 1.4
RHO_INF, P_INF = 1.0, 1.0
C_INF = np.sqrt(GAMMA * P_INF / RHO_INF)

mach_numbers = [0.5, 0.85]

def primitive_to_conservative(rho, v1, v2, P):
    return np.array([rho, rho * v1, rho * v2, P / (GAMMA - 1.0) + 0.5 * rho * (v1 * v1 + v2 * v2)])

def pressure(Q):
    return (GAMMA - 1.0) * (Q[3] - 0.5 * (Q[1] ** 2 + Q[2] ** 2) / Q[0])

for mach in mach_numbers:
    v_inf = [mach * C_INF, 0.0]
    ic = lambda x1, x2: primitive_to_conservative(RHO_INF * np.ones_like(x1), v_inf[0] * np.ones_like(x1),
                                                  np.zeros_like(x1), P_INF * np.ones_like(x1))

    claw = Euler(mesh, gamma=GAMMA)
    claw.set_initial_condition(ic)

    solver = RiemannSolver(claw, type="hll",
                           bc={1: ("slipwall", None),                        # symmetry
                               2: ("slipwall", None),                        # airfoil
                               3: ("subin", (RHO_INF, v_inf, P_INF))})       # far field

    timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

    out = Path(f"./output.M.{mach:.2f}")
    timestepper.run(T_end=END_TIME, output_dir=out, output_every=1000)

    # Pressure over the airfoil surface (cells with a face on label 2), as in Figure 15
    on_airfoil = np.any(mesh.boundary_labels == 2, axis=0)
    x_surf = mesh.cell_centers[0, on_airfoil]
    P_surf = pressure(claw.Q)[on_airfoil]
    order = np.argsort(x_surf)
    plt.figure()
    plt.plot(x_surf[order], -P_surf[order], "o", ms=3)
    plt.xlabel("$x_1$"); plt.ylabel("$-P$"); plt.title(f"NACA0012 surface pressure, M = {mach}")
    plt.savefig(out / "surface_pressure.pdf")
    plt.close()
