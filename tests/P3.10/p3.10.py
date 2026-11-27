import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from CLAW import ShallowWater
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T10: 1D Shallow Water Equations, Dam Break"""

mesh = build_1d_cartesian_mesh(np.linspace(-5.0, 5.0, 1001))   # not periodic

CFL = 0.4
END_TIME = 2.0
GRAV = 1.0

def eta0(x):
    return np.where(x < 0.0, 3.0, 1.0)

claw = ShallowWater(mesh, grav=GRAV)
claw.set_state(eta0, 0.0, 0.0)          # flat bed (h = 0), fluid at rest

# The waves do not reach the boundary over (0, T): free outflow on both ends
solver = RiemannSolver(claw, bc={1: ("out", None),
                                 2: ("out", None)})

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"),
                output_every=0,
                output_times=[0.25 * END_TIME, 0.5 * END_TIME, 0.75 * END_TIME, END_TIME])
