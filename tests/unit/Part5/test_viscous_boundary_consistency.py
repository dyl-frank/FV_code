"""Pointwise consistency identities for Navier-Stokes boundary functions.

Run: python tests/unit/Part5/test_viscous_boundary_consistency.py

Check q = q_boundary(q, n) and (f_invisc - f_visc) n = f_boundary
on states AND gradients satisfying the respective boundary conditions.
Arbitrary incompatible states need not satisfy either identity. No mesh
refinement, gradient approximation, ghost cells, or time stepping is used.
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
from CLAW import NavierStokes
from mesh import build_uniform_cartesian_mesh


CASES = ("supin", "supout", "subin", "subout", "slipwall",
         "stationary_stickwall", "moving_stickwall", "default_stickwall")


def compatible_data(claw, case):
    """Exact local primitive fields, converted analytically to (q, grad q).

    Each sample can be realized by an affine primitive field near its
    boundary point. Derivatives are in Cartesian coordinates, including
    density gradients, so conservative-to-primitive chain rules are exercised.
    """
    rng = np.random.default_rng(2391)
    angles = np.concatenate([np.arange(4) * np.pi / 2,
                             rng.uniform(0., 2 * np.pi, 12)])
    normal = np.array([np.cos(angles), np.sin(angles)])
    tangent = np.array([-normal[1], normal[0]])
    count = angles.size
    rho = rng.uniform(.8, 1.6, count)
    temperature = rng.uniform(.9, 1.4, count)
    pressure = rho * claw.R * temperature
    drho = rng.uniform(-.2, .2, (2, count))
    a, b = rng.uniform(.1, .4, (2, count))
    nn = np.einsum("ik,jk->ijk", normal, normal)
    tt = np.einsum("ik,jk->ijk", tangent, tangent)
    tn = np.einsum("ik,jk->ijk", tangent, normal)
    nt = np.einsum("ik,jk->ijk", normal, tangent)
    # D[i,j,k] = derivative of velocity component i in direction j.
    velocity = .15 * tangent + .2 * normal
    dvelocity = a * nn + b * tn
    dtemperature = .13 * tangent       # adiabatic: grad(T).n = 0
    name, qb = case, None

    if case in ("supin", "supout"):
        # Rigid rotation gives zero stress despite nonzero velocity gradients.
        # Tangential temperature variation gives zero normal heat flux.
        velocity = .15 * tangent + (1.8 if case == "supout" else -1.8) * normal
        dvelocity = a * (tn - nt)
        if case == "supin":
            qb = np.vstack([rho, velocity, pressure])
    elif case == "subin":
        velocity = .15 * tangent - .2 * normal
        qb = np.vstack([rho, velocity])
    elif case == "subout":
        # Zero traction; allow nonzero normal heat conduction, which must
        # remain in the boundary energy flux.
        dvelocity = a * (tn - nt)
        dtemperature = .13 * tangent + .17 * normal
        qb = pressure[None]
    elif case == "slipwall":
        velocity = .15 * tangent
        # No penetration, no tangential traction, but nonzero normal stress.
        dvelocity = a * nn + b * tt
    else:
        name = "stickwall"
        velocity = .15 * tangent if case == "moving_stickwall" else np.zeros_like(normal)
        # Constant wall velocity along each local wall: only normal
        # derivatives of velocity are nonzero; shear traction is nonzero.
        dvelocity = a * nn + b * tn
        qb = None if case == "default_stickwall" else velocity.copy()

    cv = claw.R / (claw.gamma - 1.)
    kinetic = .5 * np.sum(velocity**2, axis=0)
    specific_energy = cv * temperature + kinetic
    state = np.vstack([rho, rho * velocity, rho * specific_energy])
    gradient = np.empty((4, 2, count))
    gradient[0] = drho
    gradient[1:3] = velocity[:, None] * drho[None] + rho * dvelocity
    gradient[3] = (specific_energy * drho + rho * cv * dtemperature
                   + rho * np.einsum("ik,ijk->jk", velocity, dvelocity))

    # Independent analytic total normal flux: Euler transport minus Newtonian
    # traction and viscous work, with Fourier heat conduction in energy.
    divergence = np.einsum("iik->k", dvelocity)
    stress = claw.mu * (dvelocity + dvelocity.swapaxes(0, 1)
                       - (2. / 3.) * np.eye(2)[:, :, None] * divergence)
    traction = np.einsum("ijk,jk->ik", stress, normal)
    vn = np.sum(velocity * normal, axis=0)
    conductivity = claw.mu * claw.gamma * cv / claw.Pr
    exact_flux = np.empty_like(state)
    exact_flux[0] = rho * vn
    exact_flux[1:3] = rho * velocity * vn + pressure * normal - traction
    exact_flux[3] = ((state[3] + pressure) * vn
                     - np.sum(velocity * traction, axis=0)
                     - conductivity * np.sum(dtemperature * normal, axis=0))
    return state, gradient, normal, name, qb, exact_flux


class ViscousBoundaryConsistencyTests(unittest.TestCase):
    def setUp(self):
        # Geometry only initializes the equation object. Boundary evaluations
        # below use independent point samples and normals, not this mesh.
        self.mesh = build_uniform_cartesian_mesh([0., 0.], [1., 1.], [2, 2])

    def equations(self):
        for mu in (.01, .17):
            yield NavierStokes(self.mesh, gamma=1.4, mu=mu, Pr=.72, R=.8)

    def test_boundary_state_identity(self):
        for claw in self.equations():
            for case in CASES:
                with self.subTest(boundary=case, mu=claw.mu):
                    q, _, normal, name, qb, _ = compatible_data(claw, case)
                    np.testing.assert_allclose(
                        claw.q_boundary(q, normal, name, qb=qb), q,
                        rtol=1e-12, atol=1e-12,
                        err_msg="Compatible state must satisfy q = q_boundary(q, n)",
                    )

    def test_moving_stickwall_has_nonzero_shear_stress(self):
        # Local Couette profile: velocity increases from zero a distance H
        # inside the domain to U*t at the wall. Thus du_t/dn = U/H.
        # Motion alone does not imply shear; this test supplies the gradient.
        angles = np.array([0., np.pi / 2, np.pi, 3 * np.pi / 2, .37, 1.19])
        normal = np.array([np.cos(angles), np.sin(angles)])
        tangent = np.array([-normal[1], normal[0]])
        height, rho, pressure = .25, 1.2, .9
        for claw in self.equations():
            for speed in (-.1, .1):
                with self.subTest(mu=claw.mu, wall_speed=speed):
                    wall_velocity = speed * tangent
                    q = claw.to_conservative(
                        np.full(angles.size, rho), wall_velocity,
                        np.full(angles.size, pressure),
                    )
                    dvelocity = (speed / height) * np.einsum(
                        "ik,jk->ijk", tangent, normal,
                    )
                    gradient = np.zeros((4, 2, angles.size))
                    gradient[1:3] = rho * dvelocity
                    # Constant density and temperature; differentiate kinetic
                    # energy so the conservative gradient is consistent.
                    gradient[3] = rho * np.einsum(
                        "ik,ijk->jk", wall_velocity, dvelocity,
                    )
                    boundary = claw.f_boundary(
                        q, gradient, normal, "stickwall", qb=wall_velocity,
                    )
                    # At an impermeable wall, pressure has no tangential
                    # component. Total momentum flux contains minus traction.
                    shear = -np.sum(tangent * boundary[1:3], axis=0)
                    expected_shear = claw.mu * speed / height
                    self.assertTrue(np.all(np.abs(shear) > 1e-12))
                    np.testing.assert_allclose(
                        shear, expected_shear, rtol=1e-12, atol=1e-12,
                        err_msg="Moving stickwall must retain Couette shear mu*U/H",
                    )
                    np.testing.assert_allclose(
                        boundary[3], -speed * expected_shear,
                        rtol=1e-12, atol=1e-12,
                        err_msg="Moving wall energy flux must include viscous work",
                    )

    def test_boundary_total_normal_flux_identity(self):
        for claw in self.equations():
            for case in CASES:
                q, gradient, normal, name, qb, exact = compatible_data(claw, case)
                physical = np.einsum(
                    "mdk,dk->mk", claw.flux_invisc(q) - claw.flux_visc(q, gradient), normal,
                )
                boundary = claw.f_boundary(q, gradient, normal, name, qb=qb)
                # First validate the reference physical flux independently,
                # then check the requested boundary consistency identity.
                with self.subTest(boundary=case, mu=claw.mu, check="analytic physical flux"):
                    np.testing.assert_allclose(physical, exact, rtol=1e-12, atol=1e-12)
                with self.subTest(boundary=case, mu=claw.mu, check="boundary identity"):
                    np.testing.assert_allclose(
                        boundary, physical, rtol=1e-12, atol=1e-12,
                        err_msg="Compatible flux must satisfy f(q, grad q) n = f_boundary",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2, testRunner=CompactTestRunner)
