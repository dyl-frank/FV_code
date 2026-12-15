import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, 100))   # not periodic
xc = mesh.cell_centers[0]

CFL = 0.4
END_TIME = 20.0

ic = lambda x: x
beta = [ 1.0 ]


nu_vals = [1.0e-2, 1.0e-1, 1.0]

for nu in nu_vals:
    claw = LinearAdvectionDiffusion(mesh, beta, nu=nu)
    claw.set_initial_condition(ic)

    # Dirichlet q = 0 on the left (label 1, inflow since beta > 0);
    # the right boundary (label 2) is left as outflow.
    solver = RiemannSolver(claw, p=2,
                        bc={1: ("dbc", 0.0),
                            2: ("dbc", 1.0)})

    timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

    timestepper.run(T_end=END_TIME,
                    output_dir=Path(f"./output.NU.{nu:.2e}"), 
                    output_every=10)

