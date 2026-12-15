"""Reconstruction and periodic-connectivity checks.

Run: python tests/unit/run_tests.py Part3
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
from mesh import build_cartesian_mesh, build_1d_cartesian_mesh


class LinearReconstructionTests(unittest.TestCase):
    def check_linear(self, stretched, boundary):
        axes = ([np.array([0., .04, .13, .29, .52, .76, 1.]),
                 np.array([0., .07, .22, .46, .71, 1.])] if stretched else
                [np.linspace(0., 1., 7), np.linspace(0., 1., 6)])
        mesh = build_cartesian_mesh(axes)
        offset = np.array([1.2, -.4])
        slope = np.array([[.3, -.7], [-.2, .5]])
        q = offset[:, None] + slope @ mesh.cell_centers
        traces = Reconstruct.reconstruct(q, mesh, p=2, slope_method="unlim_MUSCL")
        for face in range(mesh.nfaces):
            axis = face % mesh.dim
            # Check both traces of boundary-adjacent cells, including their
            # interior-facing trace where erroneous HLL dissipation originates.
            adjacent = ((mesh.neighbor_cell[axis] < 0) |
                        (mesh.neighbor_cell[axis + mesh.dim] < 0))
            selected = adjacent if boundary else ~adjacent
            self.assertTrue(selected.any())
            expected = offset[:, None] + slope @ mesh.face_centers[:, face, selected]
            with self.subTest(face=face):
                np.testing.assert_allclose(traces[:, face, selected], expected,
                                           rtol=0., atol=1e-12)

    def test_uniform_interior_linear_exactness(self):
        self.check_linear(stretched=False, boundary=False)

    def test_uniform_boundary_adjacent_linear_exactness(self):
        self.check_linear(stretched=False, boundary=True)

    def test_nonuniform_interior_linear_exactness(self):
        self.check_linear(stretched=True, boundary=False)

    def test_nonuniform_boundary_adjacent_linear_exactness(self):
        self.check_linear(stretched=True, boundary=True)


class OneSidedSlopeTests(unittest.TestCase):
    def test_boundary_derivative_is_exact_for_quadratic_fields(self):
        for edges in (np.linspace(-1., 1., 8),
                      np.array([-1., -.91, -.62, -.1, .25, .7, 1.])):
            mesh = build_1d_cartesian_mesh(edges)
            x = mesh.cell_centers[0]
            # Two components test distinct curvatures and both wall sides.
            q = np.array([1. + .3*x + .7*x*x, -.2 + .8*x - .4*x*x])
            exact = np.array([.3 + 1.4*x, .8 - .8*x])
            faces = Reconstruct.reconstruct(q, mesh, p=2, slope_method="unlim_MUSCL")
            derivative = (faces[:, 1] - faces[:, 0]) / mesh.cell_widths[0]
            for cell in (0, mesh.ncells - 1):
                with self.subTest(cells=mesh.ncells, cell=cell):
                    np.testing.assert_allclose(derivative[:, cell], exact[:, cell],
                                               rtol=0., atol=1e-12)

    def test_short_stencils_fall_back_without_invalid_neighbors(self):
        for edges in (np.array([0., 1.]), np.array([0., .2, 1.])):
            mesh = build_1d_cartesian_mesh(edges)
            q = 1. + .3 * mesh.cell_centers
            with self.subTest(cells=mesh.ncells):
                faces = Reconstruct.reconstruct(q, mesh, p=2, slope_method="unlim_MUSCL")
                derivative = (faces[:, 1] - faces[:, 0]) / mesh.cell_widths[0]
                np.testing.assert_allclose(derivative, 0. if mesh.ncells == 1 else .3,
                                           rtol=0., atol=1e-12)


class PeriodicConnectivityTests(unittest.TestCase):
    def test_periodic_neighbors_wrap_to_actual_cells(self):
        for n in (8, 16, 32):
            with self.subTest(n=n):
                mesh = build_1d_cartesian_mesh(np.linspace(-1., 1., n + 1), periodic=True)
                cells = np.arange(n)
                np.testing.assert_array_equal(mesh.neighbor_cell[0], (cells - 1) % n)
                np.testing.assert_array_equal(mesh.neighbor_cell[1], (cells + 1) % n)
                # Exercise the production stencil across both periodic seams
                # using identical translated local linear profiles.
                for boundary_cell in (0, n - 1):
                    left, right = mesh.neighbor_cell[:, boundary_cell]
                    q = np.zeros((1, n))
                    h = 2. / n
                    q[0, [left, boundary_cell, right]] = [1. - .3*h, 1., 1. + .3*h]
                    faces = Reconstruct.reconstruct(q, mesh, p=2, slope_method="unlim_MUSCL")
                    np.testing.assert_allclose(faces[0, :, boundary_cell],
                                               [1. - .15*h, 1. + .15*h],
                                               rtol=0., atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
