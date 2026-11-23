import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

mesh = build_cartesian_mesh(
    [
        np.linspace(-3.0, 3.0, 100),
        np.linspace(-3.0, 3.0, 100),
    ],
    periodic=True
)

CFL = 0.4
END_TIME = 6.0 * 2.0**0.5

ic = lambda x1, x2: np.exp( -0.5 * (x1*x1 + x2*x2) )
speed = 1.0 / 2.0**0.5

claw = LinearAdvectionDiffusion(mesh, beta=[[speed], [speed]])
claw.set_initial_condition(ic)

solver = RiemannSolver(claw,p=2)

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path(__file__).resolve().parent / "output",
                output_every=1)

xc = mesh.to_grid(mesh.cell_centers[0])
yc = mesh.to_grid(mesh.cell_centers[1])
numerical = mesh.to_grid(claw.Q[0])

lower, upper = -3.0, 3.0
domain_length = upper - lower
x_shifted = (xc - speed * END_TIME - lower) % domain_length + lower
y_shifted = (yc - speed * END_TIME - lower) % domain_length + lower
exact = ic(x_shifted, y_shifted)
error = np.abs(numerical - exact)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
common = np.linspace(min(exact.min(), numerical.min()),
                     max(exact.max(), numerical.max()), 30)

contours = [
    axes[0].contourf(xc, yc, exact, levels=common, cmap="viridis"),
    axes[1].contourf(xc, yc, numerical, levels=common, cmap="viridis"),
]
error_contour = axes[2].contourf(xc, yc, error, levels=30, cmap="magma")

axes[0].set(title="Exact solution")
axes[1].set(title="Numerical solution")
axes[2].set(title="Absolute error")
for ax in axes:
    ax.set(xlabel="x", ylabel="y", aspect="equal")

fig.colorbar(contours[0], ax=axes[:2], label="q")
fig.colorbar(error_contour, ax=axes[2], label="|q - exact|")
fig.suptitle(f"P3.4 Linear advection at t = {END_TIME:.3f}")

figure_path = Path(__file__).resolve().parent / "p3.4.png"
fig.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close()



