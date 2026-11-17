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
        [np.linspace(0.0, 1.0, 1000), np.linspace(0.0, 1.0, 1000)]
    ),
    periodic=True
)

xc = mesh.cell_centers[0]
CFL = 0.4
END_TIME = 1.0

ic = lambda x1, x2: np.cos( 4.0 * np.pi * x2 )
beta = lambda x1, x2: np.array( [ np.sin(4.0 * np.pi * x2),  -np.cos(4.0 * np.pi * x1) ] )

claw = LinearAdvectionDiffusion(mesh, beta=beta)
claw.set_initial_condition(ic)

solver = RiemannSolver(claw)

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"), 
                output_every=0)


