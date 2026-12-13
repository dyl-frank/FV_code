"""Checks for the TS2 refinement measurements, without running a refinement study."""
import sys
import json
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "post_processing_utilities" / "part3"))
import ts2_refinement as study


class RefinementMeasurementTests(unittest.TestCase):
    def test_default_levels_match_part2_and_all_builders_use_p2(self):
        for name, config in study.cases.TS2.items():
            self.assertEqual(study.DEFAULT_LEVELS[name], config[1])
            _, solver, _ = study.build(name, 20)
            self.assertEqual(solver.p, 2)

    def test_resume_requires_snapshot_history_and_compatible_settings(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(study, "DATA", Path(folder)):
            path = study.filename("T11", 200)
            data = dict(n=200, x=np.array([[0., 1.]]), Q=np.array([[9.812, 9.812]]),
                        t=np.array([0., .2]), J=np.array([0., 0.]), flux="hll",
                        settings=json.dumps(study.SETTINGS, sort_keys=True))
            np.savez(path, **data)
            self.assertFalse(study.cache_ready("T11", 200))
            data.update(plot_t=np.array([0., .2]), plot_rho=np.ones((2, 2)),
                        plot_velocity=np.zeros((2, 2)))
            np.savez(path, **data)
            self.assertTrue(study.cache_ready("T11", 200))
            data["settings"] = json.dumps(dict(study.SETTINGS, p=1), sort_keys=True)
            np.savez(path, **data)
            self.assertFalse(study.cache_ready("T11", 200))

    def test_restriction_preserves_affine_field_and_integral(self):
        for name in ("T11", "T17", "T18"):
            with self.subTest(test=name):
                runs = []
                for n in (10, 20):
                    claw, _, _ = study.build(name, n)
                    mesh = claw.mesh
                    q = 2.0 + np.arange(1, mesh.dim + 1) @ mesh.cell_centers
                    runs.append(dict(x=mesh.cell_centers, V=mesh.cell_volumes, Q=q[None]))
                coarse, fine = runs
                restricted = study.restrict(fine, coarse)
                np.testing.assert_allclose(restricted, coarse["Q"][0], rtol=1e-13)
                self.assertAlmostEqual(np.sum(restricted * coarse["V"]),
                                       np.sum(fine["Q"][0] * fine["V"]), places=12)

    def test_output_integrals_for_constant_states(self):
        for name in study.cases.TS2:
            with self.subTest(test=name):
                claw, _, _ = study.build(name, 20)
                volume = claw.cell_volumes.sum()
                if name == "T5":
                    claw.Q[:] = 3.0
                    expected = 9.0 * volume
                elif name in ("T11", "T12"):
                    claw.set_state(2.0, 0.0, np.ones(claw.d))
                    expected = volume if name == "T11" else claw.d * volume
                else:
                    claw.set_state(2.0, np.ones(claw.d), 1.0)
                    expected = claw.d * volume if name == "T19" else 4.0 * volume
                self.assertAlmostEqual(study.cases.TS2[name][3][1](claw), expected, places=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
