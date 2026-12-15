import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import Burgers
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

mesh = build_1d_cartesian_mesh(np.linspace(-1.0, 1.0, 1001), periodic=True)

CFL = 0.4
END_TIME = 1.0
t_star = 0.8

def ic(x):
  Q0 = np.zeros_like(x, dtype=float)

  mask1 = (-0.2 <= x) & (x <= 0.2)
  Q0[mask1] = 1.0

  return Q0

claw = Burgers(mesh)
claw.set_initial_condition(ic)

solver = RiemannSolver(claw, p=2)

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"), 
                output_every=0,
                output_times = [t_star, 0.5*t_star, END_TIME])



# 2D? P3.8 is a 1D problem.
# Load the snapshots written by TimeStepper.
output_candidates = [
    Path(__file__).resolve().parent / "output" / "solution.npz",
    Path("./output/solution.npz"),
]

solution_file = next(
    (path for path in output_candidates if path.exists()),
    None,
)

if solution_file is None:
    raise FileNotFoundError(
        "Could not find output/solution.npz. "
        "Check the output_dir used by timestepper.run()."
    )

data = np.load(solution_file)
snapshot_times = data["t"]
snapshot_Q = data["Q"][:, 0, :]
snapshot_x = data["x"][0]

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    snapshot_x,
    ic(snapshot_x),
    "k--",
    linewidth=1.5,
    label="Initial condition",
)

colors = plt.cm.viridis(
    np.linspace(0.0, 1.0, len(snapshot_times))
)

for time, solution, color in zip(
    snapshot_times,
    snapshot_Q,
    colors,
):
    ax.plot(
        snapshot_x,
        solution,
        color=color,
        linewidth=1.5,
        label=f"t = {time:.3f}",
    )

ax.set(
    xlim=(-1.0, 1.0),
    xlabel="x",
    ylabel="q",
    title="P3.8 Burgers Equation",
)
ax.grid(True, alpha=0.25)
ax.legend()

figure_path = (
    Path(__file__).resolve().parent / "p3.8.png"
)
fig.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.show()
