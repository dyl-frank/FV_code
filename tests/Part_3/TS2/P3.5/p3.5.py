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
    np.array(
        [np.linspace(0.0, 1.0, 400), np.linspace(0.0, 1.0, 400)]
    ),
    periodic=True
)

xc = mesh.cell_centers[0]
CFL = 0.8
END_TIME = 1.0

ic = lambda x1, x2: np.cos( 4.0 * np.pi * x2 )
beta = lambda x1, x2: np.array( [ np.sin(4.0 * np.pi * x2),  -np.cos(4.0 * np.pi * x1) ] )

claw = LinearAdvectionDiffusion(mesh, beta=beta)
claw.set_initial_condition(ic)

solver = RiemannSolver(claw,p=2)

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"), 
                output_every=10)


# 2D plot of the initial condition and final numerical solution
X = mesh.to_grid(mesh.cell_centers[0])
Y = mesh.to_grid(mesh.cell_centers[1])

Q_initial = mesh.to_grid(claw.eval_at_cell_centers(ic))
Q_final = mesh.to_grid(claw.Q[0])

levels = np.linspace(-1.0, 1.0, 41)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5),
    constrained_layout=True,
)

initial_contour = axes[0].contourf(
    X,
    Y,
    Q_initial,
    levels=levels,
    cmap="RdBu_r",
)
axes[0].set(
    title="Initial condition",
    xlabel="x",
    ylabel="y",
    aspect="equal",
)

final_contour = axes[1].contourf(
    X,
    Y,
    Q_final,
    levels=levels,
    cmap="RdBu_r",
)
axes[1].set(
    title=f"Numerical solution at t = {END_TIME:.3f}",
    xlabel="x",
    ylabel="y",
    aspect="equal",
)

# Plot the velocity field using values evaluated on the 2D mesh.
beta_x = mesh.to_grid(claw.beta[0])
beta_y = mesh.to_grid(claw.beta[1])

stride = 20
axes[1].quiver(
    X[::stride, ::stride],
    Y[::stride, ::stride],
    beta_x[::stride, ::stride],
    beta_y[::stride, ::stride],
    color="black",
    alpha=0.55,
    scale=30,
)

fig.colorbar(initial_contour, ax=axes, label="q")
fig.savefig(
    Path(__file__).resolve().parent / "p3.5.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()

