import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import NavierStokes          # NOTE: Euler class not implemented in src/CLAW.py yet
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T14: 1D Euler Equations, Sod Shock Tube

Assumed interface: Euler(mesh, gamma=...) with conservative variables
q = [rho, rho v_1, ..., rho v_d, rho E], like ShallowWater's [rho, rho v].
"""

mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, 1001))   # not periodic

CFL = 0.4
END_TIME = 0.2
GAMMA = 1.4

def primitive_to_conservative(rho, v, P):
    """Psi: (rho, v, P) -> (rho, rho v, rho E), with rho E = P / (gamma - 1) + rho v^2 / 2."""
    return np.array([rho, rho * v, P / (GAMMA - 1.0) + 0.5 * rho * v * v])

def ic(x):
    rho = np.where(x < 0.5, 1.0, 0.125)
    v = np.zeros_like(x)
    P = np.where(x < 0.5, 1.0, 0.1)
    return primitive_to_conservative(rho, v, P)

# zero viscosity gives euler equations
claw = NavierStokes(mesh, gamma=GAMMA, mu=0.0)
claw.set_initial_condition(ic)

# The waves do not reach the boundary over (0, T): default (outflow) boundary flux
solver = RiemannSolver(claw,p=2)

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"),
                output_every=0,
                output_times=[END_TIME])

with np.load(Path("./output/solution.npz")) as data:
    x = data["x"][0]
    times = data["t"]
    density = data["f_rho"]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, density[-1], label=f"t = {times[-1]:g}")

ax.set_xlabel(r"$x$")
ax.set_ylabel(r"Density $\rho$")
ax.set_title("P3.14: Sod shock tube")
ax.legend()
fig.tight_layout()

fig.savefig("density_vs_x.png", dpi=300)
plt.close()
