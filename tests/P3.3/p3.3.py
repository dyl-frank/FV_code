import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, 10001), periodic=True)
xc = mesh.cell_centers[0]

CFL = 0.4
END_TIME = 1.0

ic = lambda x: np.sin( 2.0 * np.pi * x )
beta = [ 1.0 + 0.5 * np.sin( 2.0 * np.pi * xc )**2.0 ]

claw = LinearAdvectionDiffusion(mesh, beta)
claw.set_initial_condition(ic)

solver = RiemannSolver(claw)

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"), 
                output_every=10)


