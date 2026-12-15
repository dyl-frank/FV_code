"""Part 3 unit tests.

Run with: python tests/Part3_tests/test_part3.py
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("FV_SRC", str(ROOT / "src")))
from mesh import build_cartesian_mesh
from Reconstruct import reconstruct


class ReconstructionTests(unittest.TestCase):
    def test_reconstruction_reproduces_linear_field(self):
        """Second-order face values equal affine fields to roundoff.

        Cell averages of affine fields equal their values at cell centers.
        Exclude boundary cells: constant extrapolation there does not supply
        the linear continuation needed by the reconstruction stencil.
        """
        grids = {
            "uniform": [np.linspace(-1.0, 2.0, 9), np.linspace(-2.0, 1.0, 7)],
            "nonuniform": [np.array([-1.0, -0.8, -0.3, 0.4, 0.7, 1.5, 2.0]),
                           np.array([-2.0, -1.7, -0.9, -0.2, 0.1, 1.0])],
        }
        offsets = np.array([0.7, -1.2, 2.5])
        gradients = np.array([[1.3, -0.6], [-0.8, 1.7], [0.0, 0.0]])

        for grid_name, axes in grids.items():
            for dim in (1, 2):
                mesh = build_cartesian_mesh(axes[:dim], periodic=False)
                interior = np.all(mesh.neighbor_cell >= 0, axis=0)
                self.assertTrue(np.any(interior))
                gradient = gradients[:, :dim]
                Q = offsets[:, None] + gradient @ mesh.cell_centers
                expected = offsets[:, None, None] + np.einsum(
                    "vd,dfc->vfc", gradient, mesh.face_centers
                )

                for method in ("minmod", "superbee", "unlim_MUSCL"):
                    with self.subTest(grid=grid_name, dim=dim, slope_method=method):
                        actual = reconstruct(Q, mesh, p=2, slope_method=method)
                        self.assertEqual(actual.shape, expected.shape)
                        np.testing.assert_allclose(
                            actual[:, :, interior], expected[:, :, interior],
                            rtol=0.0, atol=1e-12,
                        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
