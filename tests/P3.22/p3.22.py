import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "base" / "mesh_generation"))
from CLAW import Euler
from convert_cfdedu_mesh import read_cfdedu_simplex_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper
from fast_solver import FastRiemannSolver, FastTimeStepper

"""T22: 2D Euler Equations, Explosion in the ND Logo

Mesh: the provided cfdedu meshes (nd0, nref 0..2; nref 2 = 70064 triangles is the reference
mesh in Figure 18). Boundary labels 1, 2, 3 (two short straight segments and the outline),
all slip walls.

Assumed interface: Euler(mesh, gamma=...) with q = [rho, rho v1, rho v2, rho E]; boundary
conditions given in primitive variables, (name, (rho_b, v_b, P_b)) or (name, None).
"""

NREF = 2
mesh = read_cfdedu_simplex_mesh(ROOT / "cfdedu_py" / "mesh" / "meshes" / f"nd0-simp-nref{NREF}p1.mat")

CFL = 2.0
END_TIME = 0.3
GAMMA = 1.4

RHO_IN, P_IN = 1.0, 1.0          # inside the three explosion regions
RHO_OUT, P_OUT = 0.125, 0.1
CENTERS = [(0.922, -0.445), (0.361, -0.179), (0.681, -0.656)]
RADIUS = 0.04

def primitive_to_conservative(rho, v1, v2, P):
    return np.array([rho, rho * v1, rho * v2, P / (GAMMA - 1.0) + 0.5 * rho * (v1 * v1 + v2 * v2)])

def ic(x1, x2):
    inside = np.zeros_like(x1, dtype=bool)
    for c1, c2 in CENTERS:
        inside |= (x1 - c1) ** 2 + (x2 - c2) ** 2 <= RADIUS ** 2
    zero = np.zeros_like(x1)
    return primitive_to_conservative(np.where(inside, RHO_IN, RHO_OUT), zero, zero,
                                     np.where(inside, P_IN, P_OUT))

claw = Euler(mesh, gamma=GAMMA)
claw.set_initial_condition(ic)

solver = FastRiemannSolver(claw, type="hll", bc={k: ("slipwall", None) for k in (1, 2, 3)})

timestepper = FastTimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"),
                output_every=10,
                output_times=[k * END_TIME / 8.0 for k in range(1, 9)])
