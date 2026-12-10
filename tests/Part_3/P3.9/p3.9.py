import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from CLAW import Burgers
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, 1001), periodic=True)

CFL = 0.025
END_TIME = 1.0

ic = lambda x: 0.2 + 1.0 / np.pi * np.sin( 2.0 * np.pi * x )

nu_vals = [1.0e-4, 1.0e-3, 1.0e-2]
index = 0
strings = ['a','b','c']
for nu in nu_vals:
    claw = Burgers(mesh, nu=nu)
    claw.set_initial_condition(ic)

    solver = RiemannSolver(claw, p=2,
                        bc={1: ("dbc", 0.2),
                            2: ("out", None)}) # uses interior value without viscous

    timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

    timestepper.run(T_end=END_TIME,
                    output_dir=Path(f"./output.NU.{nu:.2e}"), 
                    output_times=[
                        0.25 * END_TIME,
                        0.5  * END_TIME,
                        0.75 * END_TIME,
                    ])

    plt.figure(index)
    plt.plot(mesh.cell_centers[0], ic(mesh.cell_centers[0]), label="Initial condition", color="black", linewidth=2.0)
    plt.plot(mesh.cell_centers[0], claw.Q[0], label="Final solution", color="red", linewidth=2.0)
    plt.xlabel("x")
    plt.ylabel("q")
    plt.legend()
    plt.title("Burgers' equation with viscosity")

    figure_path = (
        Path(__file__).resolve().parent / f"p3.9.{strings[index]}.png"
    )
    plt.savefig(figure_path, dpi=300, bbox_inches="tight")

    plt.close()

    index += 1
