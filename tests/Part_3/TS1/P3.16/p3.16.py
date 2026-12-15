import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import NavierStokes          # NOTE: Euler class not implemented in src/CLAW.py yet
from mesh import build_uniform_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T16: 2D Euler Equations, Isentropic Vortex

Assumed interface: Euler(mesh, gamma=...) with conservative variables
q = [rho, rho v_1, rho v_2, rho E], like ShallowWater's [rho, rho v].
"""

mesh = build_uniform_cartesian_mesh([0.0, 0.0], [20.0, 14.0], [200, 140], periodic=True)

CFL = 0.4
END_TIME = 5.0 * np.sqrt(5.0)
GAMMA = 1.4

# Freestream (rho_inf = 1, M_inf = 0.5, P_inf = rho_inf / (gamma M_inf^2), theta = atan(1/2))
RHO_INF = 1.0
M_INF = 0.5
P_INF = RHO_INF / (GAMMA * M_INF**2)
C_INF = np.sqrt(GAMMA * P_INF / RHO_INF)
V_INF = M_INF * C_INF
THETA = np.arctan(0.5)
VBAR = V_INF * np.array([np.cos(THETA), np.sin(THETA)])

# Vortex parameters
XBAR = np.array([5.0, 5.0])
RC = 1.5
EPS = 0.3

def primitive_to_conservative(rho, v1, v2, P):
    """Psi: (rho, v, P) -> (rho, rho v, rho E), with rho E = P / (gamma - 1) + rho |v|^2 / 2."""
    return np.array([rho, rho * v1, rho * v2, P / (GAMMA - 1.0) + 0.5 * rho * (v1 * v1 + v2 * v2)])

def exact(t, x1, x2):
    """Analytic solution (eqs. 61-62), conservative variables, shape (4, npts).
    Distances to the vortex center use the nearest periodic image, so the initial
    condition is periodic (otherwise the velocity jumps by ~1e-3 across the seam)."""
    dx1 = (x1 - XBAR[0] - VBAR[0] * t + 10.0) % 20.0 - 10.0
    dx2 = (x2 - XBAR[1] - VBAR[1] * t + 7.0) % 14.0 - 7.0
    f = (1.0 - dx1**2 - dx2**2) / RC**2
    base = 1.0 - EPS**2 * (GAMMA - 1.0) * M_INF**2 / (8.0 * np.pi**2) * np.exp(f)
    rho = RHO_INF * base ** (1.0 / (GAMMA - 1.0))
    v1 = V_INF * (np.cos(THETA) - EPS * dx2 / (2.0 * np.pi * RC) * np.exp(0.5 * f))
    v2 = V_INF * (np.sin(THETA) + EPS * dx1 / (2.0 * np.pi * RC) * np.exp(0.5 * f))
    P = P_INF * base ** (GAMMA / (GAMMA - 1.0))
    return primitive_to_conservative(rho, v1, v2, P)

ic = lambda x1, x2: exact(0.0, x1, x2)

claw = NavierStokes(mesh, gamma=GAMMA, mu=0.0)     # zero viscosity gives euler equations
claw.set_initial_condition(ic)

solver = RiemannSolver(claw, p=2, slope_method="unlim_MUSCL")     # periodic in both directions: no boundary conditions needed

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"),
                output_every=0,
                output_times=[0.5 * END_TIME, END_TIME])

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
