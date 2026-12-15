"""Coarse-grid T6 regression against the analytical steady solution.

Run: python tests/regressions/Part5/test_t6_steady.py

q_t + q_x = nu*q_xx on [0, 1], q(0)=0, q(1)=1, q(x,0)=x.
Use nu=0.1, 20 cells, p=2/minmod, Rusanov, RK4, CFL=0.4, T=8,
matching the corresponding coarse T6 convergence-study case. No files or
cached solutions are used. Compare finite-volume states with exact cell
averages rather than point samples of the curved analytical profile.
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


class T6SteadyRegressionTests(unittest.TestCase):
    def test_coarse_solution_matches_analytical_steady_state(self):
        nu, n, end_time = .1, 20, 8.
        nodes = np.linspace(0., 1., n + 1)
        mesh = build_1d_cartesian_mesh(nodes)
        claw = LinearAdvectionDiffusion(mesh, beta=[1.], nu=nu)
        claw.set_initial_condition(lambda x: x)
        solver = RiemannSolver(
            claw, type="rusanov", p=2, slope_method="minmod",
            bc={1: ("dbc", 0.), 2: ("dbc", 1.)},
        )
        stepper = TimeStepper(claw, solver, type="rk4", cfl=.4)
        time = 0.
        while time < end_time:
            dt = min(stepper.compute_minimum_dt(), end_time - time)
            self.assertGreater(dt, 0.)
            stepper.advance_time_step(dt)
            time += dt
        self.assertTrue(np.isfinite(claw.Q).all())

        # q_s(x) = [exp((x-1)/nu) - exp(-1/nu)] / [1-exp(-1/nu)].
        # Integrate analytically over each cell; expm1 avoids cancellation.
        widths = np.diff(nodes)
        exponential_average = (
            nu / widths * np.exp((nodes[1:] - 1.) / nu)
            * (-np.expm1(-widths / nu))
        )
        exact = (exponential_average - np.exp(-1. / nu)) / (-np.expm1(-1. / nu))
        difference = np.abs(claw.Q[0] - exact)
        l1 = float(np.sum(mesh.cell_volumes * difference))
        linf = float(np.max(difference))
        residual = float(np.max(np.abs(solver.solve_F(claw.Q))))

        # Absolute tolerances on a profile spanning 0 to 1: 1% integrated
        # error and 5% maximum error on this deliberately coarse mesh.
        with self.subTest(check="steady residual"):
            self.assertLessEqual(residual, 1e-7,
                                 msg=f"T6 has not reached discrete steady state: max|dq/dt|={residual:.6g}")
        with self.subTest(check="L1 steady error"):
            self.assertLessEqual(l1, .01,
                                 msg=f"T6 nu={nu}, N={n}: L1 error={l1:.6g}")
        with self.subTest(check="maximum steady error"):
            self.assertLessEqual(linf, .05,
                                 msg=f"T6 nu={nu}, N={n}: Linf error={linf:.6g}")


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
