import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from CLAW import ShallowWater
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper


mesh = build_1d_cartesian_mesh(np.linspace(-5.0, 5.0, 1000))  
CFL = 0.4
END_TIME = 2.0

def eta0(xc):
    eta = np.ones(mesh.ncells)

    mask1 = (xc < 0.0) & (xc >= -5.0)
    eta[mask1] = 3.0
    return eta

claw = ShallowWater(mesh, grav=1.0)
solver = RiemannSolver(claw, bc={k: ("wall", None) for k in (1, 2, 3, 4)})

claw.set_state(eta0, 0.0, 0.0)

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"), 
                output_every=0)


