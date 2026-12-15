"""Stepwise TVD check for T2 with each production limiter enabled.

Uses T2's actual initial-condition function without executing its driver.
Run: python tests/unit/Part3/test_t2_total_variation.py
"""
import ast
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


def t2_initial_condition():
    source = ROOT / "tests/Part_3/TS1/P3.2/p3.2.py"
    tree = ast.parse(source.read_text())
    # Load only the IC definition: importing this driver would run its 10,000
    # cell simulation and write output. No driver statements are executed.
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "ic"]
    if len(functions) != 1:
        raise AssertionError("Expected one T2 initial-condition function")
    namespace = {"np": np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["ic"]


def periodic_total_variation(q):
    # Include the jump from the final cell back to the first cell.
    return float(np.sum(np.abs(np.roll(q, -1) - q)))


class T2TotalVariationTests(unittest.TestCase):
    def test_total_variation_does_not_increase_at_any_step(self):
        for limiter in ("minmod", "superbee"):
            with self.subTest(limiter=limiter):
                # Reduced resolution keeps this unit test fast; physics,
                # interval, end time, RK4 and CFL match the T2 driver.
                mesh = build_1d_cartesian_mesh(np.linspace(-1., 1., 201), periodic=True)
                claw = LinearAdvectionDiffusion(mesh, beta=[1.], nu=0.)
                claw.set_initial_condition(t2_initial_condition())
                solver = RiemannSolver(claw, type="rusanov", p=2, slope_method=limiter)
                stepper = TimeStepper(claw, solver, type="rk4", cfl=.4)
                previous = periodic_total_variation(claw.Q[0])
                self.assertGreater(previous, 0.)
                time, step = 0., 0
                while time < 2.:
                    dt = min(stepper.compute_minimum_dt(), 2. - time)
                    self.assertGreater(dt, 0.)
                    stepper.advance_time_step(dt)
                    time += dt
                    step += 1
                    self.assertTrue(np.isfinite(claw.Q).all())
                    current = periodic_total_variation(claw.Q[0])
                    tolerance = 1e-12 * max(1., previous)
                    self.assertLessEqual(
                        current, previous + tolerance,
                        msg=f"{limiter}: TV increased at step {step}, t={time:.8g}: "
                            f"{previous:.16g} -> {current:.16g}",
                    )
                    previous = current


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
