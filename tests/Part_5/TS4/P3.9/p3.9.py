import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import Burgers
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, 1001), periodic=True)

CFL = 0.4
END_TIME = 1.0

ic = lambda x: 0.2 + 1.0 / np.pi * np.sin( 2.0 * np.pi * x )

nu_vals = [1.0e-4, 1.0e-3, 1.0e-2]

for nu in nu_vals:
    claw = Burgers(mesh, nu=nu)
    claw.set_initial_condition(ic)

    solver = RiemannSolver(claw, 
                        bc={1: ("dbc", 0.2),
                            2: ("out", None)}) # uses interior value without viscous

    timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

    timestepper.run(T_end=END_TIME,
                    output_dir=Path(f"./output.NU.{nu:.2e}"), 
                    output_times=[
                        0.25 * END_TIME,
                        0.5  * END_TIME,
                        0.75 * END_TIME,
                        END_TIME
                    ])


