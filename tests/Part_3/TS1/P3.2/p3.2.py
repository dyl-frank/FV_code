import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

mesh = build_1d_cartesian_mesh(np.linspace(-1.0, 1.0, 10001), periodic=True)

CFL = 0.4
END_TIME = 2.0

def ic(x):
  Q0 = np.zeros_like(x, dtype=float)

  mask1 = (-0.8 <= x) & (x <= -0.6)
  Q0[mask1] = np.exp(-np.log(2) * (x[mask1] + 0.7) ** 2.0 / 0.0009)

  mask2 = (-0.4 <= x) & (x <= -0.2)
  Q0[mask2] = 1.0

  mask3 = (0.0 <= x) & (x <= 0.2)
  Q0[mask3] = 1.0 - np.abs(10.0 * (x[mask3] - 0.1))  # Fixed 10.0 -> 0.1

  mask4 = (0.4 <= x) & (x <= 0.6)
  Q0[mask4] = np.sqrt(1.0 - 100.0 * (x[mask4] - 0.5) ** 2.0)

  return Q0

claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
claw.set_initial_condition(ic)

solver = RiemannSolver(claw,p=2)

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"), 
                output_every=10)


# Plot error
xc = mesh.cell_centers
x_min, x_max = mesh.grid_coords[0][0], mesh.grid_coords[0][-1]
L = x_max - x_min
def exact(x, t):
  """ applies periodic BCs """
  return ic((x - claw.beta[0] * t - x_min) % L + x_min)

analytic_soln = exact(xc[0], END_TIME)

# Plot analytic vs numerical
plt.figure()
plt.plot(xc[0], analytic_soln, label="Analytic")
plt.plot(xc[0], claw.Q[0], label="Numerical")
plt.xlabel("x"); plt.ylabel("q(x)"); plt.title("P3.2 Analytic vs. Numerical")
plt.legend()
plt.savefig("./numerical_v_analytic", dpi = 500)
plt.close()

abs_error = np.abs(claw.Q - analytic_soln )


plt.plot(xc[0], abs_error[0])
plt.xlabel("x"); plt.ylabel("|Q - exact|"); plt.title("P3.2 Absolute error")
plt.savefig("./absolute_error", dpi = 500)
plt.close()
# print(f"max error after one period: {rel_error.max():.4e}")
