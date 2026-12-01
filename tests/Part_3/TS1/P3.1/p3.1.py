import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T1: 1D Linear Advection, Constant Velocity, Sine Wave"""

mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, 1001), periodic=True)   # 1000 cells

CFL = 0.4
END_TIME = 1.0
BETA = 1.0
ic = lambda x: np.sin(2.0 * np.pi * x)

claw = LinearAdvectionDiffusion(mesh, beta=[BETA])
claw.set_initial_condition(ic)

solver = RiemannSolver(claw,p=2)  # Use p=2 for second-order reconstruction

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"),
                output_every=0,
                output_times=[0.25 * END_TIME, 0.5 * END_TIME, 0.75 * END_TIME, END_TIME])

# Compare with the exact solution q(x, t) = sin(2 pi (x - beta t))
xc = mesh.cell_centers[0]
exact = np.sin(2.0 * np.pi * (xc - BETA * END_TIME))
abs_error = np.abs(claw.Q[0] - exact)
print(f"max |Q - exact| at t = {END_TIME}: {abs_error.max():.4e}")

plt.figure()
plt.plot(xc, exact, "k-", lw=1, label="Exact")
plt.plot(xc, claw.Q[0], "--", label="Numerical")
plt.xlabel("x"); plt.ylabel("q(x, T)"); plt.title("P3.1 Numerical vs. exact")
plt.legend()
plt.savefig("./solution.png")
plt.close()

plt.figure()
plt.plot(xc, abs_error)
plt.xlabel("x"); plt.ylabel("|Q - exact|"); plt.title("P3.1 Absolute error")
plt.savefig("./absolute_error.png")
plt.close()
