"""T1 order-of-accuracy study (Section 5.2 item 3 / 5.3 item 3).

Run from anywhere:  python tests/P3.1/P3.1Converg.py
Writes tables and plots to tests/P3.1/convergence/.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "post_processing_utilities"))
from CLAW import LinearAdvectionDiffusion
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper
from convergence import convergence_study, periodic_wrap

END_TIME = 1.0
LEVELS = [25, 50, 100, 200, 400]
OUT = Path(__file__).resolve().parent / "convergence"


def make_build(p):
    def build(n):
        mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, n + 1), periodic=True)
        claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
        claw.set_initial_condition(lambda x: np.sin(2.0 * np.pi * x))
        return TimeStepper(claw, RiemannSolver(claw, p=p), type="rk4", cfl=0.4)
    return build


def exact(t, x):
    return np.sin(2.0 * np.pi * periodic_wrap(x - t, 0.0, 1.0))


if __name__ == "__main__":
    for p, label in ((1, "T1_first_order"), (2, "T1_minmod")):
        convergence_study(make_build(p), exact, END_TIME, LEVELS,
                          name=label, out_dir=OUT, expected_order=p)
