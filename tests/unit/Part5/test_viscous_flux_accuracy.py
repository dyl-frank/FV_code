"""Manufactured-solution convergence of the production viscous face flux.

Run: python tests/unit/Part5/test_viscous_flux_accuracy.py

No time stepping or manufactured forcing is required: compare the spatial
flux directly with its analytic value at face centers. Cell data are exact
point samples, matching the solver's cell-center state convention. Both
periodic and exactly prescribed boundaries are exercised on uniform and
smoothly stretched Cartesian mesh families. This solver uses boundary
states rather than stored ghost cells; those states feed its gradients.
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
from mesh import build_cartesian_mesh
from RiemannSolvers import RiemannSolver

GAMMA, PR, GAS_R, MU = 1.4, 0.72, 1.0, 0.01
LEVELS = (16, 32, 64)


def primitive(points):
    """Smooth periodic velocity and temperature, with constant density."""
    x, y = 2 * np.pi * points
    rho = np.full_like(x, 1.2)
    u = .2 + .07 * np.sin(x) * np.cos(y)
    v = -.1 + .05 * np.cos(x) * np.sin(y)
    temperature = 1. + .1 * np.sin(x) * np.cos(y)
    return rho, np.array([u, v]), rho * GAS_R * temperature


def conservative(points):
    rho, velocity, pressure = primitive(points)
    energy = pressure / (GAMMA - 1.) + .5 * rho * np.sum(velocity**2, axis=0)
    return np.vstack([rho, rho * velocity, energy])


def exact_viscous_flux(points):
    """Independent analytic Newtonian stress and Fourier heat conduction."""
    x, y = 2 * np.pi * points
    k = 2 * np.pi
    ux = .07 * k * np.cos(x) * np.cos(y)
    uy = -.07 * k * np.sin(x) * np.sin(y)
    vx = -.05 * k * np.sin(x) * np.sin(y)
    vy = .05 * k * np.cos(x) * np.cos(y)
    tx = .1 * k * np.cos(x) * np.cos(y)
    ty = -.1 * k * np.sin(x) * np.sin(y)
    divergence = ux + vy
    tau_xx = MU * (2 * ux - (2. / 3.) * divergence)
    tau_yy = MU * (2 * vy - (2. / 3.) * divergence)
    tau_xy = MU * (uy + vx)
    _, (u, v), _ = primitive(points)
    conductivity = MU * GAMMA * GAS_R / ((GAMMA - 1.) * PR)
    flux = np.zeros((4, 2, points.shape[1]))
    flux[1, 0], flux[1, 1] = tau_xx, tau_xy
    flux[2, 0], flux[2, 1] = tau_xy, tau_yy
    flux[3, 0] = u * tau_xx + v * tau_xy + conductivity * tx
    flux[3, 1] = u * tau_xy + v * tau_yy + conductivity * ty
    return flux


def measure_errors(n, stretched, periodic):
    s = np.linspace(0., 1., n + 1)
    # A smooth, monotone mapping, compatible across periodic boundaries.
    axes = [s + amplitude * np.sin(2 * np.pi * s) / (2 * np.pi)
            for amplitude in ((.3, -.2) if stretched else (0., 0.))]
    mesh = build_cartesian_mesh(axes, periodic=periodic)
    claw = NavierStokes(mesh, gamma=GAMMA, mu=MU, Pr=PR, R=GAS_R)
    bc = {}
    if not periodic:
        for face in range(mesh.nfaces):
            boundary = mesh.neighbor_cell[face] < 0
            labels = np.unique(mesh.boundary_labels[face, boundary])
            if labels.size != 1:
                raise AssertionError("Expected one boundary label per face direction")
            rho, velocity, pressure = primitive(mesh.face_centers[:, face])
            bc[int(labels[0])] = ("supin", np.vstack([rho, velocity, pressure]))
    solver = RiemannSolver(claw, type="hll", p=2,
                           slope_method="unlim_MUSCL", bc=bc)
    recorded = []
    original_flux = claw.flux_visc

    def capture_flux(state, gradient):
        result = original_flux(state, gradient)
        recorded.append(result.copy())
        return result

    with patch.object(claw, "flux_visc", side_effect=capture_flux):
        solver.solve_F(conservative(mesh.cell_centers))
    if len(recorded) != mesh.nfaces:
        raise AssertionError("Did not capture every viscous face-flux calculation")

    errors, weights = [], []
    # Upper faces count each physical interior interface once. Include faces
    # adjacent to boundary cells; excluding them could hide boundary errors.
    # Physical boundary fluxes themselves are excluded: supin prescribes an
    # inviscid flux, and is used here solely to supply exact boundary states.
    for face in (2, 3):
        selected = mesh.neighbor_cell[face] >= 0
        normal = mesh.face_normals[:, face, selected]
        actual = np.einsum("mdk,dk->mk", recorded[face][:, :, selected], normal)
        expected = np.einsum("mdk,dk->mk",
                             exact_viscous_flux(mesh.face_centers[:, face, selected]), normal)
        np.testing.assert_allclose(actual[0], 0., rtol=0., atol=1e-14)
        errors.append(actual[1:] - expected[1:])
        weights.append(mesh.face_areas[face, selected])
    error = np.concatenate(errors, axis=1)
    weight = np.concatenate(weights)
    l2 = np.sqrt(np.sum(error**2 * weight, axis=1) / weight.sum())
    linf = np.max(np.abs(error), axis=1)
    return np.array([l2, linf])


class ManufacturedViscousFluxTests(unittest.TestCase):
    def check_second_order(self, stretched, periodic):
        errors = np.array([measure_errors(n, stretched, periodic) for n in LEVELS])
        self.assertTrue(np.isfinite(errors).all())
        self.assertTrue((errors > 0.).all())
        # Mesh mappings are fixed while the computational spacing halves.
        orders = np.log2(errors[:-1] / errors[1:])
        for norm_index, norm in enumerate(("L2", "Linf")):
            for variable, name in enumerate(("x-momentum", "y-momentum", "energy")):
                with self.subTest(norm=norm, flux=name):
                    values = errors[:, norm_index, variable]
                    rates = orders[:, norm_index, variable]
                    self.assertGreaterEqual(
                        rates[-1], 1.8,
                        msg=f"Expected second-order {name} {norm} face flux; "
                            f"N={LEVELS}, errors={values.tolist()}, "
                            f"orders={rates.tolist()}",
                    )

    def test_uniform_periodic(self):
        self.check_second_order(stretched=False, periodic=True)

    def test_stretched_periodic(self):
        self.check_second_order(stretched=True, periodic=True)

    def test_uniform_prescribed_boundaries(self):
        self.check_second_order(stretched=False, periodic=False)

    def test_stretched_prescribed_boundaries(self):
        self.check_second_order(stretched=True, periodic=False)


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
