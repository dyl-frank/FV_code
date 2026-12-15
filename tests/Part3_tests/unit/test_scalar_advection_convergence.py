"""Diagnostic convergence of smooth periodic scalar advection.

Run: python tests/Part3_tests/unit/test_scalar_advection_convergence.py

Advect sin(2*pi*x) with beta=1 on [0,1]. Compare unlimited MUSCL,
minmod and Superbee using the same meshes and fixed RK4 timesteps.
Print errors and rates at t=0.1 and after one period (t=1). Rates are
reported rather than constrained by a second-order pass threshold.
No simulation files are written. Initialization and reference values
are exact cell averages, avoiding point-value/cell-average mismatch.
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

LEVELS = (40, 80, 160, 320)
METHODS = ("unlim_MUSCL", "minmod", "superbee")
TIMES = (.1, 1.)
NORMS = ("L1", "L2", "Linf")
CFL = .4


def exact_cell_averages(centers, width, time):
    # Integral of sin(2*pi*(x-t)) divided by cell width.
    return np.sinc(width) * np.sin(2 * np.pi * (centers - time))


class SmoothScalarAdvectionDiagnostics(unittest.TestCase):
    def measure_errors(self, n, method):
        mesh = build_1d_cartesian_mesh(np.linspace(0., 1., n + 1), periodic=True)
        claw = LinearAdvectionDiffusion(mesh, beta=[1.], nu=0.)
        centers, widths = mesh.cell_centers[0], mesh.cell_widths[0]
        claw.set_initial_condition(exact_cell_averages(centers, widths, 0.))
        initial_mass = float(np.sum(claw.Q[0] * mesh.cell_volumes))
        solver = RiemannSolver(claw, type="rusanov", p=2, slope_method=method)
        stepper = TimeStepper(claw, solver, type="rk4", cfl=CFL)
        # Integer step counts land on both requested times without clipping.
        # In particular every method uses exactly the same dt on each grid.
        steps = int(round(n / CFL))
        dt = 1. / steps
        self.assertAlmostEqual(dt / (1. / n), CFL, places=14)
        sample_steps = {int(round(time / dt)): time for time in TIMES}
        for sample_step, time in sample_steps.items():
            self.assertAlmostEqual(sample_step * dt, time, places=14)
        samples = {}
        for step in range(1, steps + 1):
            stepper.advance_time_step(dt)
            self.assertTrue(np.isfinite(claw.Q).all(),
                            msg=f"{method}, N={n}: nonfinite state at step {step}")
            if step not in sample_steps:
                continue
            time = sample_steps[step]
            reference = exact_cell_averages(centers, widths, time)
            error = np.abs(claw.Q[0] - reference)
            samples[time] = np.array([
                np.sum(mesh.cell_volumes * error),
                np.sqrt(np.sum(mesh.cell_volumes * error**2)),
                np.max(error),
            ])
            mass = float(np.sum(claw.Q[0] * mesh.cell_volumes))
            self.assertAlmostEqual(mass, initial_mass, delta=1e-12,
                                   msg=f"{method}, N={n}, t={time}: mass drift")
        self.assertEqual(set(samples), set(TIMES))
        return np.array([samples[time] for time in TIMES])

    def test_report_errors_and_observed_orders(self):
        reports = []
        for method in METHODS:
            with self.subTest(method=method):
                # Shape: mesh level, snapshot time, error norm.
                errors = np.array([self.measure_errors(n, method) for n in LEVELS])
                self.assertTrue(np.isfinite(errors).all())
                self.assertTrue((errors > 0.).all())
                rates = np.log2(errors[:-1] / errors[1:])
                self.assertTrue(np.isfinite(rates).all())
                # Diagnostic only: do not assert an order threshold or require
                # monotone errors. A loss of order should remain visible data.
                for t_index, time in enumerate(TIMES):
                    for norm_index, norm in enumerate(NORMS):
                        reports.append((method, time, norm,
                                        errors[:, t_index, norm_index],
                                        rates[:, t_index, norm_index]))
        print("\nSmooth periodic sine advection: RK4, CFL=0.4, exact cell averages")
        print("Rates are diagnostic; passing means finite results and conserved mass.")
        print(f"{'Method':<13} {'t':>4} {'Norm':<4} "
              + " ".join(f"{'E'+str(n):>11}" for n in LEVELS)
              + "   p40->80 p80->160 p160->320")
        for method, time, norm, errors, rates in reports:
            print(f"{method:<13} {time:>4.1f} {norm:<4} "
                  + " ".join(f"{error:11.4e}" for error in errors)
                  + "   " + " ".join(f"{rate:8.3f}" for rate in rates))


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
