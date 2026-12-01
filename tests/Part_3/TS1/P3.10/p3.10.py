import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from CLAW import ShallowWater
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T10: 1D Shallow Water Equations, Dam Break"""

mesh = build_1d_cartesian_mesh(np.linspace(-5.0, 5.0, 1001))   # not periodic

CFL = 0.4
END_TIME = 2.0
GRAV = 1.0

def eta0(x):
    return np.where(x < 0.0, 3.0, 1.0)

claw = ShallowWater(mesh, grav=GRAV) 
claw.set_state(eta0, 0.0, 0.0)          # flat bed (h = 0), fluid at rest

# The waves do not reach the boundary over (0, T): free outflow on both ends
solver = RiemannSolver(claw, bc={1: ("out", None),
                                 2: ("out", None)}, p=2)  # Use p=2 for second-order reconstruction

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"),
                output_every=0,
                output_times=[0.25 * END_TIME, 0.5 * END_TIME, 0.75 * END_TIME, END_TIME])

folder = Path(__file__).resolve().parent
with np.load(folder / "output" / "solution.npz") as data:
    x = data["x"][0]                  # (ncells,)
    times = data["t"]                 # (nsnapshots,)
    total_depth = data["f_eta"] + data["f_h"]

fig, ax = plt.subplots(figsize=(8, 5))

for i, t in enumerate(times):
    ax.plot(x, total_depth[i], label=f"t = {t:g}")

ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$\eta + h$")
ax.set_title("P3.10: Dam break")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()

fig.savefig(folder / "eta_plus_h.png", dpi=300)
plt.close()