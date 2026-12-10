import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import NavierStokes          # NOTE: Euler class not implemented in src/CLAW.py yet
from mesh import build_uniform_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

mesh = build_uniform_cartesian_mesh([0.0, 0.0], [20.0, 14.0], [200, 140], periodic=True)

with np.load(Path("./output/solution.npz")) as data:
    X = mesh.to_grid(data["x"][0])
    Y = mesh.to_grid(data["x"][1])
    initial_density = mesh.to_grid(data["f_rho"][0])
    final_density = mesh.to_grid(data["f_rho"][-1])
    final_time = data["t"][-1]

# Shared color scale across both plots.
vmin = initial_density.min()
vmax = initial_density.max()
levels = np.linspace(vmin, vmax, 41)
norm = plt.Normalize(vmin=vmin, vmax=vmax)

for density, title, filename in [
    (initial_density, "Initial density at t = 0",
     "initial_density_contour.png"),
    (final_density, f"Density at t = {final_time:.4f}",
     "density_contour.png"),
]:
    fig, ax = plt.subplots(figsize=(9, 6))

    contour = ax.contourf(
    X, Y, density,
    levels=levels,
    norm=norm,
    cmap="viridis",
    extend="both",
    )
    fig.colorbar(contour, ax=ax, label=r"Density $\rho$")

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_title(f"P3.16: {title}")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(filename, dpi=300)

plt.close()