import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import QuasiOneDEuler   # NOTE: not implemented in src/CLAW.py yet
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

"""T13: Quasi-1D Euler Equations, Parabolic Nozzle (steady state)

Assumed interface (section 2.5):
    QuasiOneDEuler(mesh, area=A, dAdx=A', gamma=...)   with A, A' functions of x
    conservative variables q = [A rho, A rho v, A rho E]
    boundary conditions ("subin", (rho_b, v_b, P_b)) and ("subout", (rho_b, v_b, P_b)), in
    primitive variables; each condition uses the entries it prescribes (subin: rho, P;
    subout: P), the others are ignored.
"""

mesh = build_1d_cartesian_mesh(np.linspace(0.0, 10.0, 201))   # not periodic

CFL = 0.4
END_TIME = 200.0          # marched to steady state (Part 2 item 4: also track the residual)
GAMMA = 1.4
RHO_IN, P_IN = 1.0, 1.0   # subsonic inlet  (x = 0)
P_OUT = 0.7               # subsonic outlet (x = 10)

throat_areas = [0.5, 1.0, 1.5]

def make_area(mu):
    """A(x) = 3 + 4 (mu - 3) (x/10) (1 - x/10)  (eq. 58) and its derivative."""
    area = lambda x: 3.0 + 4.0 * (mu - 3.0) * (x / 10.0) * (1.0 - x / 10.0)
    darea = lambda x: 0.4 * (mu - 3.0) * (1.0 - 2.0 * x / 10.0)
    return area, darea

def primitive_to_conservative(A, rho, v, P):
    """Psi: (rho, v, P) -> (A rho, A rho v, A rho E)."""
    return A * np.array([rho, rho * v, P / (GAMMA - 1.0) + 0.5 * rho * v * v])

for mu in throat_areas:
    area, darea = make_area(mu)

    # Initial guess: fluid at rest at the inlet state (the outlet pressure drives the flow)
    ic = lambda x: primitive_to_conservative(area(x), RHO_IN * np.ones_like(x), np.zeros_like(x),
                                             P_IN * np.ones_like(x))

    claw = QuasiOneDEuler(mesh, area=area, dAdx=darea, gamma=GAMMA)
    claw.set_initial_condition(ic)

    solver = RiemannSolver(claw, type="hll", p=2,
                           bc={1: ("subin", (RHO_IN, [0.0], P_IN)),
                               2: ("subout", (RHO_IN, [0.0], P_OUT))})

    timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

    timestepper.run(T_end=END_TIME,
                    output_dir=Path(f"./output.MU.{mu:.1f}"),
                    output_every=500)
