import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, 1000), periodic=True)

CFL = 0.4
END_TIME = 1.0
ic = lambda x: np.sin(2.0 * np.pi * x)

claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
claw.set_initial_condition(ic)

solver = RiemannSolver(claw, p=2)  # Use p=2 for linear reconstruction

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"), 
                output_every=10)

# Plot error
xc = mesh.cell_centers
print(xc)
analytic_soln = np.sin( 2.0*np.pi * (xc - END_TIME) )
abs_error = np.abs(claw.Q - analytic_soln )

plt.figure()
plt.plot(xc[0], abs_error[0])
plt.xlabel("x"); plt.ylabel("|Q - exact|"); plt.title("P3.1 Absolute error")
plt.savefig("./absolute_error", dpi = 500)

plt.figure()
plt.plot(xc[0], claw.Q[0], linewidth=3, linestyle='--', color='orange',label="Numerical")
plt.plot(xc[0], analytic_soln[0], linewidth=1, label="Analytical")
plt.xlabel("x"); plt.ylabel("Q"); plt.title("P3.1 Solution")
plt.legend()
plt.savefig("./solution", dpi = 500)
# print(f"max error after one period: {rel_error.max():.4e}")
