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

"""T21: 2D Euler Equations, Explosion in a Regular Pentagon

Mesh: the provided cfdedu meshes (regpoly0cfg2, nref 0..7; nref 7 = 11049 triangles is the
reference mesh in Figure 17). Boundary labels 1..5 = the five sides, all slip walls.

Assumed interface: Euler(mesh, gamma=...) with q = [rho, rho v1, rho v2, rho E]; boundary
conditions given in primitive variables, (name, (rho_b, v_b, P_b)) or (name, None).
"""

NREF = 7
mesh = read_cfdedu_simplex_mesh(ROOT / "cfdedu_py" / "mesh" / "meshes" / f"regpoly0cfg2-simp-nref{NREF}p1.mat")

CFL = 0.4
END_TIME = 1.5
GAMMA = 1.4

RHO_IN, P_IN = 1.0, 1.0          # inside D = {(x1 - 0.3)^2 + (x2 - 0.3)^2 <= 0.2^2}
RHO_OUT, P_OUT = 0.125, 0.1

def primitive_to_conservative(rho, v1, v2, P):
    return np.array([rho, rho * v1, rho * v2, P / (GAMMA - 1.0) + 0.5 * rho * (v1 * v1 + v2 * v2)])

def ic(x1, x2):
    inside = (x1 - 0.3) ** 2 + (x2 - 0.3) ** 2 <= 0.2 ** 2
    zero = np.zeros_like(x1)
    return primitive_to_conservative(np.where(inside, RHO_IN, RHO_OUT), zero, zero,
                                     np.where(inside, P_IN, P_OUT))

claw = Euler(mesh, gamma=GAMMA)
claw.set_initial_condition(ic)

solver = RiemannSolver(claw, type="hll", bc={k: ("slipwall", None) for k in (1, 2, 3, 4, 5)})

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"),
                output_every=0,
                output_times=[k * END_TIME / 8.0 for k in range(1, 9)])
