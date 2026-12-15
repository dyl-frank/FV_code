"""Show that the Part 5 uniform face-gradient and T6 tests catch bugs.

Run: python3 tests/Part5_tests/bug_injections/test_bug_injection.py
Mutations affect temporary source copies only; target assertions are unchanged.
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


class Part5BugInjectionTests(unittest.TestCase):
    def check_bug_is_caught(self, test_path, test_name, source_name,
                            original, broken, expected_failure):
        with tempfile.TemporaryDirectory(prefix="fv-part5-bug-") as temporary:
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

            target = source / source_name
            healthy = target.read_text()
            self.assertEqual(healthy.count(original), 1,
                             "Mutation must match exactly one production code block")
            target.write_text(healthy.replace(original, broken, 1))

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

    def test_uniform_linear_face_gradient_catches_wrong_center_distance(self):
        # On a uniform mesh hl=hr=h. Using hl+hr instead of (hl+hr)/2
        # doubles the center distance and halves the normal face derivative.
        self.check_bug_is_caught(
            "tests/Part5_tests/unit/test_face_gradients.py",
            "LinearFaceGradientTests.test_uniform_interior_faces",
            "RiemannSolvers.py",
            '                corr = (qr - Q) / (0.5 * (hl + hr)) - np.einsum("mdk,dk->mk", gavg, n)\n',
            '                corr = (qr - Q) / (hl + hr) - np.einsum("mdk,dk->mk", gavg, n)\n',
            "Linear conservative-field face gradients must be exact",
        )

    def test_t6_regression_catches_halved_diffusion_coefficient(self):
        # A coefficient scaling bug changes the effective nu from 0.1 to 0.05.
        # The regression still compares against its original nu=0.1 solution.
        self.check_bug_is_caught(
            "tests/Part5_tests/regressions/test_t6_steady.py",
            "T6SteadyRegressionTests.test_coarse_solution_matches_analytical_steady_state",
            "CLAW.py",
            "        self.nu = self.eval_at_cell_centers(nu) if callable(nu) else nu\n",
            "        self.nu = 0.5 * (self.eval_at_cell_centers(nu) if callable(nu) else nu)\n",
            "T6 nu=0.1, N=20: L1 error=",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
