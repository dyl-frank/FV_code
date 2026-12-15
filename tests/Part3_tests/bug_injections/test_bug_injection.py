"""Demonstrate that two existing Part 3 tests reject broken reconstruction.

Run: python tests/Part3_tests/bug_injections/test_bug_injection.py
Each check runs the original test on healthy and mutated temporary source copies.
The production source and the original test assertions are never modified.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))
from unit_test_support import CompactTestRunner


class Part3BugInjectionTests(unittest.TestCase):
    def check_bug_is_caught(self, test_path, test_name, original, broken,
                            expected_failure):
        with tempfile.TemporaryDirectory(prefix="fv-part3-bug-") as temporary:
            source = Path(temporary) / "src"
            shutil.copytree(ROOT / "src", source,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            environment = dict(os.environ, FV_SRC=str(source),
                               PYTHONDONTWRITEBYTECODE="1")
            command = [sys.executable, str(ROOT / test_path), test_name]

            def run_target():
                return subprocess.run(command, cwd=ROOT, env=environment,
                                      capture_output=True, text=True, timeout=120)

            baseline = run_target()
            baseline_output = baseline.stdout + baseline.stderr
            self.assertEqual(baseline.returncode, 0, baseline_output)
            self.assertIn("Ran 1 test", baseline_output)

            reconstruction = source / "Reconstruct.py"
            healthy = reconstruction.read_text()
            self.assertEqual(healthy.count(original), 1,
                             "Mutation must match exactly one production code block")
            reconstruction.write_text(healthy.replace(original, broken, 1))

            mutant = run_target()
            mutant_output = mutant.stdout + mutant.stderr
            self.assertEqual(mutant.returncode, 1, mutant_output)
            self.assertIn("Ran 1 test", mutant_output)
            self.assertIn(f"FAIL {test_name}", mutant_output)
            self.assertIn(expected_failure, mutant_output)
            self.assertNotIn("ERROR", mutant_output,
                             "An execution error does not demonstrate bug detection")
            print(f"\n{test_name}: healthy PASS; injected bug CAUGHT", flush=True)
            print(mutant_output.strip(), flush=True)

    def test_linear_field_unit_test_catches_halved_slope(self):
        # A missing factor of two in the face displacement destroys linear
        # exactness while preserving the constant part of the field.
        self.check_bug_is_caught(
            "tests/Part3_tests/unit/test_reconstruction.py",
            "LinearReconstructionTests.test_uniform_interior_linear_exactness",
            "        faces[:, minus] -= 0.5 * width * slope\n"
            "        faces[:, plus] += 0.5 * width * slope\n",
            "        faces[:, minus] -= 0.25 * width * slope\n"
            "        faces[:, plus] += 0.25 * width * slope\n",
            "Mismatched elements",
        )

    def test_accuracy_regression_catches_first_order_reconstruction(self):
        # Accidentally dispatching p=2 to the p=1 branch discards MUSCL slopes
        # and reduces the observed spatial convergence rate to about one.
        self.check_bug_is_caught(
            "tests/Part3_tests/regressions/test_t1_accuracy.py",
            "T1AccuracyRegressionTests.test_coarse_grid_observed_l1_order_at_least_1_9",
            "    if p == 1:\n",
            "    if p in (1, 2):\n",
            "T1 unlimited MUSCL coarse-grid L1 order",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
