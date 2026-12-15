"""Linear-field exactness of the viscous gradients used by solve_F.

Run from the repository root:
    python tests/unit/Part5/test_face_gradients.py
    python tests/unit/run_tests.py Part5

The expected gradients are analytic, not a reimplementation of the solver.
Spies capture the gradients actually passed to the viscous/boundary fluxes.
No time integration or saved simulation output is needed.
"""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "unit"))
from unit_test_support import CompactTestRunner
sys.path.insert(0, os.environ.get("FV_SRC", str(ROOT / "src")))
from CLAW import NavierStokes
from mesh import build_cartesian_mesh, build_uniform_cartesian_mesh
from RiemannSolvers import RiemannSolver


class LinearFaceGradientTests(unittest.TestCase):
    # Each conservative variable has nonzero derivatives in both directions.
    # These coefficients keep density and pressure positive throughout [0, 1]^2.
    OFFSET = np.array([2.0, 0.2, -0.1, 5.0])
    GRADIENT = np.array([[0.10, -0.15],
                         [0.30, 0.20],
                         [-0.25, 0.35],
                         [0.40, -0.30]])

    def field(self, points):
        return self.OFFSET[:, None] + self.GRADIENT @ points

    def capture_gradients(self, uniform):
        if uniform:
            mesh = build_uniform_cartesian_mesh([0., 0.], [1., 1.], [6, 5])
        else:
            # Unequal widths in both directions, with unequal successive changes.
            mesh = build_cartesian_mesh([
                np.array([0., .04, .13, .29, .52, .76, 1.]),
                np.array([0., .07, .22, .46, .71, 1.]),
            ])
        claw = NavierStokes(mesh, mu=0.01)
        state = self.field(mesh.cell_centers)

        # Prescribe the analytic trace at every boundary face. Convert to the
        # primitive data expected by supin; this isolates gradient construction
        # from the choice of physical cavity boundary conditions.
        bc = {}
        for face in range(mesh.nfaces):
            boundary = mesh.neighbor_cell[face] < 0
            labels = np.unique(mesh.boundary_labels[face, boundary])
            self.assertEqual(labels.size, 1)
            trace = self.field(mesh.face_centers[:, face])
            rho, _, velocity, pressure = claw._prim(trace)
            bc[int(labels[0])] = ("supin", np.vstack([rho, velocity, pressure]))
        solver = RiemannSolver(claw, type="hll", p=2,
                               slope_method="unlim_MUSCL", bc=bc)
        interior_gradients, boundary_gradients = [], []
        original_viscous = claw.flux_visc
        original_boundary = claw.f_boundary

        def record_viscous(u, gradient):
            interior_gradients.append(gradient.copy())
            return original_viscous(u, gradient)

        def record_boundary(u, gradient, normal, name, qb=None, gb=None):
            boundary_gradients.append(gradient.copy())
            return original_boundary(u, gradient, normal, name, qb=qb, gb=gb)

        with patch.object(claw, "flux_visc", side_effect=record_viscous), \
                patch.object(claw, "f_boundary", side_effect=record_boundary):
            solver.solve_F(state)

        self.assertEqual(len(interior_gradients), mesh.nfaces)
        self.assertEqual(len(boundary_gradients), mesh.nfaces)
        return mesh, interior_gradients, boundary_gradients

    def check_faces(self, uniform, boundary):
        mesh, interior_gradients, boundary_gradients = self.capture_gradients(uniform)
        gradients = boundary_gradients if boundary else interior_gradients
        for face, gradient in enumerate(gradients):
            selected = (mesh.neighbor_cell[face] < 0) if boundary else (mesh.neighbor_cell[face] >= 0)
            self.assertTrue(selected.any())
            expected = np.broadcast_to(self.GRADIENT[:, :, None], gradient[:, :, selected].shape)
            axis = face % mesh.dim
            for component, directions in (("normal", [axis]),
                                          ("tangential", [1 - axis])):
                with self.subTest(face=face, component=component):
                    np.testing.assert_allclose(
                        gradient[:, :, selected][:, directions], expected[:, directions],
                        rtol=0., atol=1e-12,
                        err_msg="Linear conservative-field face gradients must be exact",
                    )

    def test_uniform_interior_faces(self):
        self.check_faces(uniform=True, boundary=False)

    def test_uniform_boundary_faces(self):
        self.check_faces(uniform=True, boundary=True)

    def test_nonuniform_interior_faces(self):
        self.check_faces(uniform=False, boundary=False)

    def test_nonuniform_boundary_faces(self):
        self.check_faces(uniform=False, boundary=True)


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
