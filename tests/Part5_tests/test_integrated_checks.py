"""Verify volume weighting, conservative restriction, and incomplete-mesh handling."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "integrated_checks", ROOT / "post_processing_utilities/part5/integrated_checks.py")
checks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checks)


class IntegratedChecks(unittest.TestCase):
    def test_nonuniform_saved_geometry_and_cell_order(self):
        # Two cells in reverse order, with widths .75 and .25.
        edges, volumes, order = checks.geometry(
            np.array([[0., .25, 1.]]), np.array([[1, 0], [2, 1]]),
            np.array([[.625, .125]]))
        np.testing.assert_allclose(volumes[order], [.25, .75])
        np.testing.assert_allclose(edges[0], [0., .25, 1.])
        result = checks.integrals(np.array([[2., 4.]]), volumes[order])
        self.assertAlmostEqual(result["scalar_content"], 3.5)
        self.assertAlmostEqual(result["J"], 13.)

    def test_stretched_2d_restriction_preserves_integral(self):
        ce = [np.array([0., .5, 1.]), np.array([0., .1, 1.])]
        fe = [np.array([0., .25, .5, .75, 1.]), np.array([0., .03, .1, .4, 1.])]
        state = np.arange(1., 17.).reshape(1, 1, 16)
        fine = dict(Q=state, shape=(4, 4), edges=fe)
        coarse = dict(Q=np.zeros((1, 1, 4)), shape=(2, 2), edges=ce)
        averaged = checks.restrict(fine, coarse)
        fv = np.outer(np.diff(fe[0]), np.diff(fe[1])).ravel()
        cv = np.outer(np.diff(ce[0]), np.diff(ce[1])).ravel()
        self.assertAlmostEqual(float(averaged[0] @ cv), float(state[0, 0] @ fv))
        # First coarse cell contains values 1,2,5,6, with unequal y weights.
        self.assertAlmostEqual(averaged[0, 0], .5*(.3*1+.7*2+.3*5+.7*6))

    def test_kinetic_energy_uses_density_and_volume(self):
        state = np.array([[2., 1.], [6., 0.], [8., 2.], [30., 10.]])
        result = checks.integrals(state, np.array([.1, .9]))
        self.assertAlmostEqual(result["J"], 4.3)
        self.assertAlmostEqual(result["mass"], 1.1)
        self.assertAlmostEqual(result["total_energy"], 12.)

    def test_gap_is_not_an_adjacent_comparison(self):
        histories = [dict(test="T9", parameter=.01, quantity="scalar_content", n=n,
                          t=1., value=.2, initial=.2, change=0., relative_change=0.)
                     for n in (100, 400, 800)]
        rows = checks.quantity_table(histories)
        self.assertTrue(np.isnan(rows[1]["relative_mesh_change"]))
        self.assertEqual(rows[2]["relative_mesh_change"], 0.)
        self.assertTrue(all(r["conservation_check"] == "pass" for r in rows))

    def test_zero_reference_does_not_invent_percentage(self):
        self.assertTrue(np.isnan(checks.relative(1., 0.)))
        self.assertEqual(checks.relative(0., 0.), 0.)


if __name__ == "__main__":
    unittest.main()
