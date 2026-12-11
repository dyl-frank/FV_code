import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

pi = np.pi
mesh = build_cartesian_mesh(
    np.array(
        [np.linspace(-1.0, 1.0, 400), np.linspace(-1.0, 1.0, 400)]
    )
)

xc = mesh.cell_centers[0]
CFL = 0.4
END_TIME = 4.0

ic = lambda x1, x2: np.exp( -1.0 * ( (x1 - 0.2)**2.0 + (x2 - 0.2)**2.0 ) / 0.2 )
beta = lambda x1, x2: np.array( [ np.sin( pi*x1 )*np.cos( pi*x2 ),  -np.cos( pi*x1 )*np.sin( pi * x2 ) ] )

claw = LinearAdvectionDiffusion(mesh, beta=beta, nu=1.0E-3)
claw.set_initial_condition(ic)

solver = RiemannSolver(claw, p=2, bc={
    1: ("nbc", 0.0),   # left:   dq/dn = 0
    2: ("dbc", 0.0),   # bottom: q = 0 
    3: ("nbc", 0.0),   # right:  dq/dn = 0
    4: ("nbc", 0.0),   # top:    dq/dn = 0
})

timestepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)

timestepper.run(T_end=END_TIME,
                output_dir=Path("./output"), 
                output_every=10)


