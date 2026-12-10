import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import ShallowWater
from mesh import build_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper


mesh = build_cartesian_mesh([np.linspace(0, 50, 401), np.linspace(0, 50, 401)]) 
CFL = 0.4
END_TIME = 2.0

def eta0(x1, x2):
    eta = np.ones(mesh.ncells)

    mask1 = (x1 - 25.0)**2.0 + (x2 - 25.0)**2.0 <= 11.0*11.0
    eta[mask1] = 10.0
    return eta

claw = ShallowWater(mesh, grav=9.8,p=2)
solver = RiemannSolver(claw, bc={k: ("wall", None) for k in (1, 2, 3, 4)}, p=2, slope_method="minmod")

claw.set_state(eta0, 0.0, [0.0, 0.0])

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"), 
                output_every=5)
