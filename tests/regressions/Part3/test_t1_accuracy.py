"""T1 coarse-grid observed-order regression using unlimited MUSCL reconstruction.

Run: python tests/regressions/Part3/test_t1_accuracy.py

Periodic sine advection on [0, 1], beta=1, T=1, p=2, unlimited MUSCL, RK4,
CFL=0.4. The 25/50-cell pair matches the first two T1 study levels.
Require L1 observed order log2(E_25/E_50) >= 1.9. No output files or caches.
"""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "unit"))
from unit_test_support import CompactTestRunner
sys.path.insert(0, os.environ.get("FV_SRC", str(ROOT / "src")))
from CLAW import LinearAdvectionDiffusion
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper


class T1AccuracyRegressionTests(unittest.TestCase):
    def test_coarse_grid_observed_l1_order_at_least_1_9(self):
        levels = (25, 50)
        errors = []
        for n in levels:
            mesh = build_1d_cartesian_mesh(np.linspace(0., 1., n + 1), periodic=True)
            claw = LinearAdvectionDiffusion(mesh, beta=[1.], nu=0.)
            claw.set_initial_condition(lambda x: np.sin(2. * np.pi * x))
            solver = RiemannSolver(claw, type="rusanov", p=2, slope_method="unlim_MUSCL")
            stepper = TimeStepper(claw, solver, type="rk4", cfl=.4)
            time = 0.
            while time < 1.:
                dt = min(stepper.compute_minimum_dt(), 1. - time)
                self.assertGreater(dt, 0.)
                stepper.advance_time_step(dt)
                time += dt
            self.assertTrue(np.isfinite(claw.Q).all(), msg=f"T1 nonfinite state at N={n}")
            exact = np.sin(2. * np.pi * (mesh.cell_centers[0] - 1.))
            error = float(np.sum(mesh.cell_volumes * np.abs(claw.Q[0] - exact)))
            self.assertTrue(np.isfinite(error) and error > 0., msg=f"Invalid T1 L1 error at N={n}: {error}")
            errors.append(error)
        order = float(np.log2(errors[0] / errors[1]))
        self.assertGreaterEqual(
            order, 1.9,
            msg=f"T1 unlimited MUSCL coarse-grid L1 order {order:.6f} < 1.9; "
                f"N={levels}, errors={errors}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
