import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import ShallowWater
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper


# Coarsest passing output check: 6400 -> 12800 cells, |delta J|/|J| = 0.5800%.
mesh = build_1d_cartesian_mesh(np.linspace(0.0, 2.0, 12800 + 1))
CFL = 0.4
END_TIME = 0.2
eps = 0.2

def eta0(xc):
    eta = np.ones(mesh.ncells)
    mask1 = (xc <= 1.2) & (xc >= 1.1)
    eta[mask1] = 1 + eps
    return eta

def h(xc):
    h = np.zeros(mesh.ncells)
    mask1 = (xc <= 1.6) & (xc >= 1.4)
    h[mask1] = -0.25 * ( 1.0 + np.cos( 10.0*np.pi * (xc[mask1] - 1.5)) )
    return h
    
def grad_h(xc):
    # analytic dh/dx = -db/dx (zero outside the bump)
    g = np.zeros(mesh.ncells)
    mask = (xc <= 1.6) & (xc >= 1.4)
    g[mask] = 2.5 * np.pi * np.sin(10.0*np.pi * (xc[mask] - 1.5))
    return g

claw = ShallowWater(mesh, grav=9.812)
solver = RiemannSolver(claw, type="hll", bc={k: ("wall", None) for k in (1, 2)}, p=2, slope_method="minmod")

claw.set_state(eta0, h, 0.0, grad_h=grad_h)

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(
    T_end=END_TIME,
    output_dir=Path("./output"),
    output_every=0,
    output_times=[
        0.25 * END_TIME,
        0.5 * END_TIME,
        0.75 * END_TIME,
        END_TIME,
    ],
)




