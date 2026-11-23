import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from CLAW import NavierStokes
from mesh import build_uniform_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

RE = 100.0                    
GAMMA, PR = 1.4, 0.72
RHO_INF, P_INF = 1.0, 1.0 / GAMMA
V_LID = 0.1
END_TIME = 60.0
CFL = 0.4
N = 49                          

mesh = build_uniform_cartesian_mesh([0.0, 0.0], [1.0, 1.0], [N, N])
claw = NavierStokes(mesh, gamma=GAMMA, mu=RHO_INF * V_LID * 1.0 / RE, Pr=PR)
claw.set_state(RHO_INF, 0.0, P_INF)                      # stationary fluid

# labels: 1 = x1 low, 2 = x2 low, 3 = x1 high, 4 = x2 high (top lid)
bc = {1: ("stickwall", [0.0, 0.0]),
      2: ("stickwall", [0.0, 0.0]),
      3: ("stickwall", [0.0, 0.0]),
      4: ("stickwall", [V_LID, 0.0])}
solver = RiemannSolver(claw, type="hll", bc=bc)
timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path(f"./output.Re.{int(RE)}"),
                output_times=[k * END_TIME / 5 for k in range(1, 6)])
