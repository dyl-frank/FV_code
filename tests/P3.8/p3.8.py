import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from CLAW import Burgers
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

mesh = build_1d_cartesian_mesh(np.linspace(-1.0, 1.0, 1001), periodic=True)

CFL = 0.4
END_TIME = 1.0
t_star = 0.8

def ic(x):
  Q0 = np.zeros_like(x, dtype=float)

  mask1 = (-0.2 <= x) & (x <= 0.2)
  Q0[mask1] = 1.0

  return Q0

claw = Burgers(mesh)
claw.set_initial_condition(ic)

solver = RiemannSolver(claw)

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"), 
                output_every=0,
                output_times = [t_star, 0.5*t_star, END_TIME])


