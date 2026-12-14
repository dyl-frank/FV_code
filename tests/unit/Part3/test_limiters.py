"""Limiter checks for smooth linear monotone data and local extrema.

Run: python tests/unit/Part3/test_limiters.py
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
import Reconstruct
from mesh import build_1d_cartesian_mesh


class LimiterTests(unittest.TestCase):
    def test_unlimited_slope_preserved_on_linear_monotone_data(self):
        # For curved monotone data minmod/Superbee may legitimately differ
        # from the centered unlimited slope. Equal one-sided slopes (r=1)
        # are the smooth-data consistency requirement tested here.
        for edges in (np.linspace(-1., 1., 10),
                      np.array([-1., -.9, -.6, -.2, .1, .55, 1.])):
            mesh = build_1d_cartesian_mesh(edges)
            selected = np.all(mesh.neighbor_cell >= 0, axis=0)
            for slope in (-.7, .7):
                q = 1.3 + slope * mesh.cell_centers
                unlimited = Reconstruct.reconstruct(q, mesh, p=2, slope_method="unlim_MUSCL")
                for limiter in ("minmod", "superbee"):
                    with self.subTest(limiter=limiter, slope=slope, cells=mesh.ncells):
                        limited = Reconstruct.reconstruct(q, mesh, p=2, slope_method=limiter)
                        actual_slope = (limited[:, 1] - limited[:, 0]) / mesh.cell_widths[0]
                        np.testing.assert_allclose(actual_slope[:, selected], slope,
                                                   rtol=0., atol=1e-12)
                        np.testing.assert_allclose(limited[:, :, selected],
                                                   unlimited[:, :, selected],
                                                   rtol=0., atol=1e-12)

    def test_zero_slope_at_local_maximum_and_minimum(self):
        mesh = build_1d_cartesian_mesh(np.linspace(-1., 1., 6))
        # Asymmetric extrema ensure zero cannot result just from cancellation
        # in the unlimited centered slope.
        for sign in (-1., 1.):
            q = sign * np.array([[0., 1., 3., 2., .5]])
            for limiter in ("minmod", "superbee"):
                with self.subTest(limiter=limiter, sign=sign):
                    faces = Reconstruct.reconstruct(q, mesh, p=2, slope_method=limiter)
                    np.testing.assert_allclose(faces[:, :, 2], np.repeat(q[:, 2, None], mesh.nfaces, axis=1),
                                               rtol=0., atol=1e-14)


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
