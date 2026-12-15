"""Diagnostic convergence of a smooth periodic Euler entropy wave.

Run: python tests/Part3_tests/unit/test_euler_entropy_wave.py

rho=1+0.2*sin(2*pi*(x-t)), u=1, p=1, gamma=1.4 on periodic [0,1].
The constant-pressure/velocity density wave is an exact Euler solution.
Compare unlimited MUSCL, minmod and Superbee with Rusanov/RK4 on identical
meshes and fixed timesteps. Report density errors/rates at t=0.1 and t=1;
there is no convergence-order threshold. Require physical finite states and
conservation; report drift from the exact constant pressure and velocity.
Use exact conservative cell averages and write no simulation output files.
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
from CLAW import Euler
from mesh import build_1d_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

LEVELS = (40, 80, 160, 320)
METHODS = ("unlim_MUSCL", "minmod", "superbee")
TIMES = (.1, 1.)
NORMS = ("L1", "L2", "Linf")
GAMMA, VELOCITY, PRESSURE, AMPLITUDE = 1.4, 1., 1., .2


def exact_cell_averages(centers, widths, time):
    rho = 1. + AMPLITUDE * np.sinc(widths) * np.sin(
        2 * np.pi * (centers - VELOCITY * time)
    )
    # Since u and p are constant, all conservative averages are affine in
    # average density; no quadrature or nonlinear primitive averaging is needed.
    return np.array([rho, VELOCITY * rho,
                     PRESSURE / (GAMMA - 1.) + .5 * VELOCITY**2 * rho])


class EulerEntropyWaveDiagnostics(unittest.TestCase):
    def measure_errors(self, n, method):
        mesh = build_1d_cartesian_mesh(np.linspace(0., 1., n + 1), periodic=True)
        centers, widths = mesh.cell_centers[0], mesh.cell_widths[0]
        claw = Euler(mesh, gamma=GAMMA)
        claw.set_initial_condition(exact_cell_averages(centers, widths, 0.))
        initial_integrals = np.sum(claw.Q * mesh.cell_volumes, axis=1)
        solver = RiemannSolver(claw, type="rusanov", p=2, slope_method=method)
        stepper = TimeStepper(claw, solver, type="rk4", cfl=.4)
        # dt/h=1/6 keeps acoustic CFL below .4 for the exact density range
        # [0.8,1.2]. Both requested times are integer step counts on every grid.
        steps = 6 * n
        dt = 1. / steps
        max_exact_speed = abs(VELOCITY) + np.sqrt(GAMMA * PRESSURE / (1. - AMPLITUDE))
        self.assertLessEqual(dt / (1. / n) * max_exact_speed, .4)
        sample_steps = {int(round(time / dt)): time for time in TIMES}
        for sample_step, time in sample_steps.items():
            self.assertAlmostEqual(sample_step * dt, time, places=14)
        samples, invariant_errors = {}, {}
        for step in range(1, steps + 1):
            stepper.advance_time_step(dt)
            q = claw.Q
            self.assertTrue(np.isfinite(q).all(),
                            msg=f"{method}, N={n}: nonfinite state at step {step}")
            # Compute primitives independently of the production conversion.
            rho = q[0]
            self.assertTrue((rho > 0.).all(), msg=f"{method}, N={n}: nonpositive density")
            velocity = q[1] / rho
            pressure = (GAMMA - 1.) * (q[2] - .5 * q[1]**2 / rho)
            self.assertTrue((pressure > 0.).all(), msg=f"{method}, N={n}: nonpositive pressure")
            if step not in sample_steps:
                continue
            time = sample_steps[step]
            error = np.abs(rho - exact_cell_averages(centers, widths, time)[0])
            samples[time] = np.array([
                np.sum(mesh.cell_volumes * error),
                np.sqrt(np.sum(mesh.cell_volumes * error**2)),
                np.max(error),
            ])
            integrals = np.sum(q * mesh.cell_volumes, axis=1)
            np.testing.assert_allclose(integrals, initial_integrals, rtol=0., atol=1e-11,
                                       err_msg=f"{method}, N={n}, t={time}: conservation failure")
            invariant_errors[time] = np.array([
                np.max(np.abs(velocity - VELOCITY)),
                np.max(np.abs(pressure - PRESSURE)),
            ])
        self.assertEqual(set(samples), set(TIMES))
        return (np.array([samples[time] for time in TIMES]),
                np.array([invariant_errors[time] for time in TIMES]))

    def test_report_density_errors_and_observed_orders(self):
        reports, invariants = [], []
        for method in METHODS:
            with self.subTest(method=method):
                results = [self.measure_errors(n, method) for n in LEVELS]
                errors = np.array([result[0] for result in results])
                self.assertTrue(np.isfinite(errors).all())
                self.assertTrue((errors > 0.).all())
                rates = np.log2(errors[:-1] / errors[1:])
                self.assertTrue(np.isfinite(rates).all())
                # Rates remain diagnostic, including any loss of order.
                for t_index, time in enumerate(TIMES):
                    for norm_index, norm in enumerate(NORMS):
                        reports.append((method, time, norm,
                                        errors[:, t_index, norm_index],
                                        rates[:, t_index, norm_index]))
                invariants.append((method, np.max([result[1] for result in results], axis=(0, 1))))
        print("\nPeriodic Euler entropy wave: Rusanov/RK4, dt/h=1/6, exact cell averages")
        print("Density rates and u/p drift are diagnostic; pass checks physical states and conservation.")
        print(f"{'Method':<13} {'t':>4} {'Norm':<4} "
              + " ".join(f"{'E'+str(n):>11}" for n in LEVELS)
              + "   p40->80 p80->160 p160->320")
        for method, time, norm, errors, rates in reports:
            print(f"{method:<13} {time:>4.1f} {norm:<4} "
                  + " ".join(f"{error:11.4e}" for error in errors)
                  + "   " + " ".join(f"{rate:8.3f}" for rate in rates))
        for method, (velocity_error, pressure_error) in invariants:
            print(f"{method}: maximum sampled |u-u0|={velocity_error:.3e}, "
                  f"|p-p0|={pressure_error:.3e}")


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
