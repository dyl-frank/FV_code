import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

mesh = build_cartesian_mesh(
    np.array(
        [np.linspace(-3.0, 3.0, 100), np.linspace(-3.0, 3.0, 100)]
    ),
    periodic=True
)

xc = mesh.cell_centers[0]
print(xc)
CFL = 0.4
END_TIME = 6.0 * 2.0**0.5

ic = lambda x1, x2: np.exp( -0.5 * (x1*x1 + x2*x2) )
beta = np.zeros((400, 400))
beta[:,:] = 1.0/(2.0**0.5)

claw = LinearAdvectionDiffusion(mesh, beta=[[1.0/(2.0**0.5)], [1.0/(2.0**0.5)]])
claw.set_initial_condition(ic)

solver = RiemannSolver(claw)

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"), 
                output_every=1)


