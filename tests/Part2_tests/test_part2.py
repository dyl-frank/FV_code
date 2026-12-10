"""Part 2 unit and regression tests (Section 5.2 item 6).

    python tests/Part2_tests/test_part2.py

Deterministic (fixed random seed), runs in well under a minute. FV_SRC selects another
source tree (used to demonstrate that the tests catch an injected bug).
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("FV_SRC", str(ROOT / "src")))
import eigen
from CLAW import Burgers, Euler, LinearAdvectionDiffusion, QuasiOneDEuler, ShallowWater
from mesh import build_1d_cartesian_mesh, build_uniform_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

K = 40                       # number of random states
RNG_SEED = 1234


def line(n=K, a=0.0, b=1.0, periodic=False):
    return build_1d_cartesian_mesh(np.linspace(a, b, n + 1), periodic=periodic)


def square(periodic=False):
    return build_uniform_cartesian_mesh([0, 0], [1, 1], [8, 5], periodic=periodic)


def normals(rng, d):
    n = rng.normal(size=(d, K))
    return n / np.linalg.norm(n, axis=0)


def states(claw, rng):
    """K random admissible states (n_vars, K)."""
    d = claw.d
    if isinstance(claw, ShallowWater):
        rho = rng.uniform(0.5, 3.0, K)
        return np.vstack([rho, rho * rng.uniform(-2, 2, (d, K))])
    if isinstance(claw, Euler):
        u = claw.to_conservative(rng.uniform(0.2, 3, K), rng.uniform(-2, 2, (d, K)),
                                 rng.uniform(0.2, 3, K))
        return u * claw.A if isinstance(claw, QuasiOneDEuler) else u
    return rng.uniform(-2, 2, (1, K))


def equation_sets():
    m1, m2 = line(), square()
    return {
        "advection 1D": LinearAdvectionDiffusion(m1, beta=[1.3]),
        "advection 2D": LinearAdvectionDiffusion(m2, beta=np.array([[0.6], [-0.8]])),
        "Burgers": Burgers(m1),
        "SWE 1D": ShallowWater(m1, grav=1.0),
        "SWE 2D": ShallowWater(m2, grav=9.8),
        "Euler 1D": Euler(m1),
        "Euler 2D": Euler(m2),
        "quasi-1D Euler": QuasiOneDEuler(m1, area=lambda x: 2.0 + x, dAdx=lambda x: 1.0 + 0 * x),
    }


def normal_flux(claw, u, n):
    return np.einsum("mdk,dk->mk", claw.flux_invisc(u), n)


class FluxTests(unittest.TestCase):
    def test_flux_consistency(self):
        rng = np.random.default_rng(RNG_SEED)
        for name, claw in equation_sets().items():
            for kind in ("rusanov", "hll"):
                with self.subTest(eq=name, flux=kind):
                    u, n = states(claw, rng), normals(rng, claw.d)
                    f = RiemannSolver(claw, type=kind)._numerical_flux(u, u.copy(), n)
                    np.testing.assert_allclose(f, normal_flux(claw, u, n), rtol=1e-12, atol=1e-12)

    def test_flux_conservation(self):
        rng = np.random.default_rng(RNG_SEED)
        for name, claw in equation_sets().items():
            for kind in ("rusanov", "hll"):
                with self.subTest(eq=name, flux=kind):
                    a, b, n = states(claw, rng), states(claw, rng), normals(rng, claw.d)
                    F = RiemannSolver(claw, type=kind)._numerical_flux
                    np.testing.assert_allclose(F(a, b, n), -F(b, a, -n), rtol=1e-12, atol=1e-11)


class JacobianTests(unittest.TestCase):
    CASES = ("SWE 1D", "SWE 2D", "Euler 1D", "Euler 2D", "quasi-1D Euler")

    def _each(self):
        rng = np.random.default_rng(RNG_SEED)
        sets = equation_sets()
        for name in self.CASES:
            claw = sets[name]
            U, N = states(claw, rng), normals(rng, claw.d)
            fun = eigen.shallow_water if isinstance(claw, ShallowWater) else eigen.euler
            for k in range(0, K, 5):
                yield name, claw, U[:, k], N[:, k], fun(U[:, k], N[:, k])

    def test_jacobian_finite_difference(self):
        for name, claw, u, n, (B, *_) in self._each():
            with self.subTest(eq=name):
                m = u.size
                step = 1e-6 * np.maximum(np.abs(u), 1.0)
                up = u[:, None] + np.diag(step)
                um = u[:, None] - np.diag(step)
                nn = np.repeat(n[:, None], m, axis=1)
                fd = (normal_flux(claw, up, nn) - normal_flux(claw, um, nn)) / (2 * step)
                np.testing.assert_allclose(B, fd, rtol=1e-6, atol=1e-6)

    def test_eigendecomposition(self):
        for name, claw, u, n, (B, V, L, Vi) in self._each():
            with self.subTest(eq=name):
                np.testing.assert_allclose(V @ Vi, np.eye(u.size), atol=1e-10)
                np.testing.assert_allclose(V @ L @ Vi, B, atol=1e-9)

    def test_scalar_jacobians(self):
        rng = np.random.default_rng(RNG_SEED)
        sets = equation_sets()
        for name in ("advection 1D", "advection 2D", "Burgers"):
            claw = sets[name]
            u, n = states(claw, rng), normals(rng, claw.d)
            B = u[0] * n[0] if name == "Burgers" else np.sum(claw.beta * n, axis=0)
            fd = (normal_flux(claw, u + 1e-6, n) - normal_flux(claw, u - 1e-6, n)) / 2e-6
            with self.subTest(eq=name):
                np.testing.assert_allclose(fd[0], B, rtol=1e-7, atol=1e-8)


class BoundaryTests(unittest.TestCase):
    """Eq. (6): for a state satisfying the condition, q^B(q, n) = q and f^B(q, 0, n) = f(q) n."""

    def _check(self, claw, u, n, bc, qb=None):
        g = np.zeros((u.shape[0], claw.d, u.shape[1]))
        np.testing.assert_allclose(claw.q_boundary(u, n, bc, qb=qb), u, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(claw.f_boundary(u, g, n, bc, qb=qb, gb=0.0),
                                   normal_flux(claw, u, n), rtol=1e-12, atol=1e-11)

    def test_bc_advection(self):
        rng = np.random.default_rng(RNG_SEED)
        for claw in (equation_sets()["advection 1D"], equation_sets()["advection 2D"]):
            u, n = states(claw, rng), normals(rng, claw.d)
            for bc in ("char", "dbc", "nbc"):
                with self.subTest(bc=bc, d=claw.d):
                    self._check(claw, u, n, bc, qb=u)

    def test_bc_burgers(self):
        rng = np.random.default_rng(RNG_SEED)
        claw = equation_sets()["Burgers"]
        u, n = states(claw, rng), np.sign(normals(rng, 1))
        for bc in ("char", "dbc", "out"):
            with self.subTest(bc=bc):
                self._check(claw, u, n, bc, qb=u)

    def test_bc_shallow_water(self):
        rng = np.random.default_rng(RNG_SEED)
        for name in ("SWE 1D", "SWE 2D"):
            claw = equation_sets()[name]
            u, n = states(claw, rng), normals(rng, claw.d)
            w = u.copy()
            w[1:] -= np.sum(u[1:] * n, axis=0) * n
            for bc, q, qb in (("in", u, u), ("out", u, None), ("wall", w, None)):
                with self.subTest(eq=name, bc=bc):
                    self._check(claw, q, n, bc, qb=qb)

    def test_bc_euler(self):
        rng = np.random.default_rng(RNG_SEED)
        for d, claw in ((1, equation_sets()["Euler 1D"]), (2, equation_sets()["Euler 2D"])):
            n = normals(rng, d)
            # one prescribed state, repeated: boundary data are constants
            rho, v, P = 1.3, np.array([0.7, -0.4][:d]), 0.9
            u = np.repeat(claw.to_conservative([rho], v[:, None], [P]), K, axis=1)
            for bc, qb in (("supin", (rho, v, P)), ("subin", (rho, v)), ("subout", (P,)),
                           ("supout", None)):
                with self.subTest(d=d, bc=bc):
                    self._check(claw, u, n, bc, qb=qb)
            vt = v[:, None] - np.sum(v[:, None] * n, axis=0) * n
            w = claw.to_conservative(np.full(K, rho), vt, np.full(K, P))
            for bc, state, qb in (("slipwall", w, None), ("stickwall", u, v)):
                with self.subTest(d=d, bc=bc):
                    self._check(claw, state, n, bc, qb=qb)

    def test_bc_quasi1d(self):
        claw = equation_sets()["quasi-1D Euler"]
        rho, v, P = 1.1, 0.4, 0.8
        u = claw.A * claw.to_conservative(np.full(K, rho), np.full((1, K), v), np.full(K, P))
        n = np.where(np.arange(K) % 2, 1.0, -1.0)[None]
        for bc in ("subin", "subout"):
            with self.subTest(bc=bc):
                self._check(claw, u, n, bc, qb=(rho, [v], P))


class _ODE:
    """Right-hand side of q' = lambda(q) used to measure the order of the time integrator."""
    def solve_F(self, Q):
        return -Q * Q


class _State:
    Q = None


class TimeIntegratorTests(unittest.TestCase):
    def _order(self, kind):
        err = []
        for n in (20, 40, 80):
            claw = _State()
            claw.Q = np.array([[1.0]])
            stepper = TimeStepper(claw, _ODE(), type=kind)
            for _ in range(n):
                stepper.advance_time_step(1.0 / n)
            err.append(abs(claw.Q[0, 0] - 0.5))                 # exact: 1 / (1 + t)
        return np.log2(err[-2] / err[-1])

    def test_time_integrator_order(self):
        for kind, p in (("rk1", 1), ("rk3", 3), ("rk4", 4)):
            with self.subTest(scheme=kind):
                self.assertAlmostEqual(self._order(kind), p, delta=0.15)


class ConservationTests(unittest.TestCase):
    def test_discrete_conservation(self):
        rng = np.random.default_rng(RNG_SEED)
        m1, m2 = line(periodic=True), square(periodic=True)
        claws = (LinearAdvectionDiffusion(m1, beta=[1.0]), Burgers(m1), ShallowWater(m1, grav=1.0),
                 Euler(m1), ShallowWater(m2, grav=9.8), Euler(m2),
                 LinearAdvectionDiffusion(m2, beta=lambda x, y: np.array(
                     [np.sin(2 * np.pi * y), np.cos(2 * np.pi * x)])))
        for claw in claws:
            with self.subTest(eq=type(claw).__name__, d=claw.d):
                Q = states(claw, rng)[:, :claw.ncells]
                if claw.n_vars > 1:                      # mild perturbation of a rest state
                    Q = 0.9 * Q.mean(axis=1, keepdims=True) + 0.1 * Q
                claw.set_initial_condition(Q)
                solver = RiemannSolver(claw, type="hll" if claw.n_vars > 1 else "rusanov")
                stepper = TimeStepper(claw, solver, type="rk4", cfl=0.4)
                V = claw.cell_volumes
                before = (claw.Q * V).sum(axis=1)
                for _ in range(20):
                    stepper.advance_time_step(stepper.compute_minimum_dt())
                scale = (np.abs(claw.Q) * V).sum(axis=1).max()
                np.testing.assert_allclose((claw.Q * V).sum(axis=1), before, atol=1e-12 * scale)


# ---------------------------------------------------------------- regression tests
MAX_STEPS = 5000


def _guard(stepper):
    """Fail instead of hanging if a broken scheme blows up and the time step collapses."""
    compute, count = stepper.compute_minimum_dt, [0]

    def guarded():
        count[0] += 1
        dt = compute()
        if count[0] > MAX_STEPS or not np.isfinite(dt):
            raise AssertionError(f"run did not finish: step {count[0]}, dt = {dt}")
        return dt

    stepper.compute_minimum_dt = guarded
    return stepper


def _load(folder, script):
    spec = importlib.util.spec_from_file_location(script[:-3].replace(".", "_"),
                                                  ROOT / "tests" / folder / script)
    mod = importlib.util.module_from_spec(spec)
    sys.path.append(str(ROOT / "post_processing_utilities"))
    spec.loader.exec_module(mod)
    return mod


def _l1(folder, script, n, T, dt_over_h=None):
    """L1 error of the first variable of the first-order scheme on n cells at time T."""
    mod = _load(folder, script)
    stepper = mod.make_build(1)(n)
    mesh = stepper.claw.mesh
    if dt_over_h is not None:
        dt = dt_over_h(mod) * mesh.cell_widths.min()
        stepper.compute_minimum_dt = lambda: dt
    with tempfile.TemporaryDirectory() as tmp:
        _guard(stepper).run(T_end=T, output_dir=Path(tmp))
    q = np.atleast_2d(mod.exact(T, mesh.cell_centers[0]))[0]
    return float(np.sum(np.abs(stepper.claw.Q[0] - q) * mesh.cell_volumes) / mesh.cell_volumes.sum())


class RegressionTests(unittest.TestCase):
    # stored values of the L1 error; a run must reproduce them to 2 %
    LAKE_VMAX = 1.4763e-1            # not well balanced: spurious velocity on 200 cells
    STORED = {"T1": 2.0762e-1, "T8": 2.5068e-2, "T14": 2.1812e-2}

    def _compare(self, key, err):
        ref = self.STORED[key]
        self.assertLess(abs(err - ref), 0.02 * ref, f"{key}: L1 = {err:.6e}, stored {ref:.6e}")

    def test_regression_T1(self):
        self._compare("T1", _l1("P3.1", "P3.1Converg.py", 50, 1.0))

    def test_regression_T8(self):
        self._compare("T8", _l1("P3.8", "P3.8Converg.py", 100, 0.4, lambda m: 0.4))

    def test_regression_T14(self):
        self._compare("T14", _l1("P3.14", "P3.14Converg.py", 100, 0.2,
                                 lambda m: 0.4 / m.MAX_SPEED))

    def test_lake_at_rest_T11(self):
        """Spurious velocity of the undisturbed lake over the bump reproduces its stored value."""
        mesh = line(200, 0.0, 2.0)
        x = mesh.cell_centers[0]
        s = np.where((x >= 1.4) & (x <= 1.6), 1.0, 0.0)
        h = -s * 0.25 * (1 + np.cos(10 * np.pi * (x - 1.5)))
        dh = s * 2.5 * np.pi * np.sin(10 * np.pi * (x - 1.5))
        claw = ShallowWater(mesh, grav=9.812)
        claw.set_state(1.0, h, 0.0, grad_h=dh[None])
        solver = RiemannSolver(claw, type="hll", bc={1: ("wall", None), 2: ("wall", None)})
        with tempfile.TemporaryDirectory() as tmp:
            _guard(TimeStepper(claw, solver, type="rk4", cfl=0.4)).run(T_end=0.2, output_dir=Path(tmp))
        vmax = np.abs(claw.Q[1] / claw.Q[0]).max()
        self.assertLess(abs(vmax - self.LAKE_VMAX), 0.02 * self.LAKE_VMAX, f"max |v| = {vmax:.6e}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
