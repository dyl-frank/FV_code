"""Unit, regression and fast-vs-NumPy tests for the finite volume code (Sections 5.2-5.5).

    python src/run_tests.py              # everything: tests + bug-injection (mutation) check
    python src/run_tests.py --no-mutants # tests only
    python src/run_tests.py -k Fast      # only tests whose id contains "Fast"
    python src/run_tests.py -v           # one line per test

Everything is deterministic (fixed seeds) and runs in under 5 s once numba's on-disk cache is
warm. The first run after a change to fast_solver.py compiles the numba kernels (tens of
seconds); the runner reports that time separately.

Groups (class prefixes):
    P2*   Part 2 unit tests: numerical flux consistency / conservation, Jacobians and their
          eigendecomposition, boundary-function consistency (eq. 6), time-integrator order,
          discrete conservation; regressions T1, T8, T14 against the exact solution.
    P3*   Part 3: linear reconstruction is exact, limiter behaviour, TV of T2 does not grow,
          observed order on T1 >= 1.9.
    P4*   Part 4: sanity of every provided mesh, unstructured code on a Cartesian mesh
          reproduces the Cartesian code, conservation on a closed-wall domain (T21),
          free-stream preservation, regression T4 on the coarsest provided mesh.
    P5*   Part 5: face gradients exact for linear fields, viscous flux second order against a
          manufactured solution, viscous boundary functions (eq. 6), moving stick wall,
          mirror symmetry of T23, regression T6.
    X*    Extra stress tests: hand-written flux formulas, rotational invariance, positivity
          (123 problem), Burgers entropy (no expansion shock), extreme magnitudes, input
          validation, TimeStepper.run landing on output times.
    Fast* fast_solver (numba) against the NumPy solver: every compiled kernel, every boundary
          code, unstructured meshes, source term / offset / reference reconstruction, all
          Runge-Kutta steppers, full runs, determinism, fallbacks, time step.

Tests decorated with @known_issue document a real defect found in the code: they are run, and
reported as KNOWN-ISSUE while they fail; if one starts passing (the defect was fixed) the run
fails until the decorator is removed.

The bug-injection check (mutation_tests.py) then inserts 59 plausible bugs one at a time
(a sign, an index, a missing factor of one half, ...) and requires every one to be caught.
"""
import argparse
import functools
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT / "base" / "mesh_generation"))

import eigen                                                         # noqa: E402
import Reconstruct                                                   # noqa: E402
from CLAW import (Burgers, Euler, LinearAdvectionDiffusion, NavierStokes,  # noqa: E402
                  QuasiOneDEuler, ShallowWater)
from mesh import (Mesh, build_1d_cartesian_mesh, build_cartesian_mesh,  # noqa: E402
                  build_uniform_cartesian_mesh, load_mesh)
from RiemannSolvers import RiemannSolver                             # noqa: E402
from TimeStepping import TimeStepper                                 # noqa: E402

K = 40                      # random states per check
SEED = 20261211
GAMMA = 1.4
MESH_DIR = ROOT / "cfdedu_py" / "mesh" / "meshes"
NPZ_MESH_DIR = ROOT / "base" / "mesh_generation" / "meshes"


# ====================================================================
# helpers
# ====================================================================
def rng():
    return np.random.default_rng(SEED)


KNOWN_PREFIX = "KNOWN-ISSUE: "


def known_issue(reason):
    """Mark a test that exposes a real defect in the code. Only an AssertionError counts as the
    known defect (reported as a skip with KNOWN_PREFIX); any other exception is still an error,
    and a pass fails the test, so the decorator is removed once the defect is fixed."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self):
            try:
                fn(self)
            except AssertionError:
                raise unittest.SkipTest(KNOWN_PREFIX + reason)
            self.fail("known issue no longer reproduces (fixed?): remove @known_issue")
        wrapper.__known_issue__ = reason
        return wrapper
    return deco


def line(n=K, a=0.0, b=1.0, periodic=False):
    return build_1d_cartesian_mesh(np.linspace(a, b, n + 1), periodic=periodic)


def square(nx=8, ny=5, periodic=False):
    return build_uniform_cartesian_mesh([0, 0], [1, 1], [nx, ny], periodic=periodic)


def stretched(n, ratio):
    """Geometrically stretched edges on [0, 1] (ratio of neighbouring widths)."""
    e = np.r_[0.0, np.cumsum(ratio ** np.arange(n))]
    return e / e[-1]


def unit_normals(r, d, k=K):
    n = r.normal(size=(d, k))
    return n / np.linalg.norm(n, axis=0)


def nflux(claw, u, n):
    return np.einsum("mdk,dk->mk", claw.flux_invisc(u), n)


def states(claw, r, k=K):
    """k random admissible states (n_vars, k)."""
    d = claw.d
    if isinstance(claw, ShallowWater):
        rho = r.uniform(0.5, 3.0, k)
        return np.vstack([rho, rho * r.uniform(-2, 2, (d, k))])
    if isinstance(claw, NavierStokes):
        u = claw.to_conservative(r.uniform(0.2, 3, k), r.uniform(-2, 2, (d, k)), r.uniform(0.2, 3, k))
        return u * claw.A[:k] if isinstance(claw, QuasiOneDEuler) else u
    return r.uniform(-2, 2, (1, k))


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


def march(stepper, T, dt_fn=None, max_steps=20000):
    """Advance to exactly T without I/O; fails instead of hanging if dt collapses."""
    t, steps = 0.0, 0
    while t < T * (1 - 1e-14):
        dt = stepper.compute_minimum_dt() if dt_fn is None else dt_fn()
        if not np.isfinite(dt) or dt <= 0 or steps > max_steps:
            raise AssertionError(f"run did not finish: step {steps}, dt = {dt}")
        dt = min(dt, T - t)
        stepper.advance_time_step(dt)
        t += dt
        steps += 1
    return steps


def cell_avg_1d(f, mesh, nq=4):
    """Gauss-Legendre cell averages of f(x) on a 1D mesh."""
    xg, wg = np.polynomial.legendre.leggauss(nq)
    e = mesh.grid_coords[0]
    a, b = e[:-1], e[1:]
    pts = 0.5 * (a + b)[None] + 0.5 * (b - a)[None] * xg[:, None]
    return np.einsum("q,q...k->...k", wg / 2, np.asarray(f(pts)))


def l1(Q, Qe, V):
    return float(np.sum(np.abs(Q - Qe) * V) / V.sum())


def sod_exact(t, x, x0=0.5):
    """Exact Sod solution (rho, u, P) (Toro ch. 4): left rarefaction, contact, right shock."""
    from scipy.optimize import brentq
    rl, ul, pl, rr, ur, pr = 1.0, 0.0, 1.0, 0.125, 0.0, 0.1
    g = GAMMA

    def fk(p, rk, pk):
        ck = np.sqrt(g * pk / rk)
        if p > pk:
            A, B = 2 / ((g + 1) * rk), (g - 1) / (g + 1) * pk
            return (p - pk) * np.sqrt(A / (p + B))
        return 2 * ck / (g - 1) * ((p / pk) ** ((g - 1) / (2 * g)) - 1)
    ps = brentq(lambda p: fk(p, rl, pl) + fk(p, rr, pr) + ur - ul, 1e-10, 10, xtol=1e-15)
    us = 0.5 * (ul + ur) + 0.5 * (fk(ps, rr, pr) - fk(ps, rl, pl))
    cl, cr = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)
    rsl = rl * (ps / pl) ** (1 / g)
    g1 = (g - 1) / (g + 1)
    rsr = rr * (ps / pr + g1) / (g1 * ps / pr + 1)
    head, tail = ul - cl, us - np.sqrt(g * ps / rsl)
    ss = ur + cr * np.sqrt((g + 1) / (2 * g) * ps / pr + (g - 1) / (2 * g))
    xi = (np.asarray(x, float) - x0) / t
    cf = 2 / (g + 1) * (cl + 0.5 * (g - 1) * (ul - xi))
    uf = 2 / (g + 1) * (cl + 0.5 * (g - 1) * ul + xi)
    reg = [xi <= head, xi <= tail, xi <= us, xi <= ss]
    rho = np.select(reg, [rl, rl * (cf / cl) ** (2 / (g - 1)), rsl, rsr], default=rr)
    u = np.select(reg, [ul, uf, us, us], default=ur)
    P = np.select(reg, [pl, pl * (cf / cl) ** (2 * g / (g - 1)), ps, ps], default=pr)
    return rho, u, P


def provided_meshes():
    """Every provided mesh: the cfdedu .mat meshes and the converted .npz meshes."""
    from convert_cfdedu_mesh import read_cfdedu_simplex_mesh
    out = [(p.name, lambda p=p: read_cfdedu_simplex_mesh(p)) for p in sorted(MESH_DIR.glob("*.mat"))]
    out += [(p.name, lambda p=p: load_mesh(p)) for p in sorted(NPZ_MESH_DIR.glob("*.npz"))]
    return out


_MESH_CACHE = {}


def provided(name):
    if name not in _MESH_CACHE:
        _MESH_CACHE[name] = dict(provided_meshes())[name]()
    return _MESH_CACHE[name]


# ====================================================================
# PART 2: first order, inviscid, Cartesian
# ====================================================================
class P2Flux(unittest.TestCase):
    def test_consistency(self):
        """F*(u, u, n) = f(u) n for every law and both fluxes."""
        r = rng()
        for name, claw in equation_sets().items():
            for kind in ("rusanov", "hll"):
                with self.subTest(eq=name, flux=kind):
                    u, n = states(claw, r), unit_normals(r, claw.d)
                    f = RiemannSolver(claw, type=kind)._numerical_flux(u, u.copy(), n)
                    np.testing.assert_allclose(f, nflux(claw, u, n), rtol=1e-12, atol=1e-12)

    def test_conservation(self):
        """F*(a, b, n) = -F*(b, a, -n)."""
        r = rng()
        for name, claw in equation_sets().items():
            for kind in ("rusanov", "hll"):
                with self.subTest(eq=name, flux=kind):
                    a, b, n = states(claw, r), states(claw, r), unit_normals(r, claw.d)
                    F = RiemannSolver(claw, type=kind)._numerical_flux
                    np.testing.assert_allclose(F(a, b, n), -F(b, a, -n), rtol=1e-12, atol=1e-11)

    def test_upwind_scalar(self):
        """Linear advection: both fluxes reduce to exact upwinding, F = beta.n u_upwind."""
        r = rng()
        claw = equation_sets()["advection 2D"]
        a, b, n = states(claw, r), states(claw, r), unit_normals(r, 2)
        bn = np.sum(claw.beta * n, axis=0)
        up = np.where(bn >= 0, a[0], b[0]) * bn
        for kind in ("rusanov", "hll"):
            with self.subTest(flux=kind):
                np.testing.assert_allclose(RiemannSolver(claw, type=kind)._numerical_flux(a, b, n)[0],
                                           up, rtol=1e-12, atol=1e-12)


    def test_systems_against_reference_formulas(self):
        """SWE and Euler: Rusanov and HLL equal textbook formulas built from the eigenvalues of
        eigen.py (independent of the solver), so the star state and the dissipation are pinned."""
        r = rng()
        for name in ("SWE 1D", "SWE 2D", "Euler 1D", "Euler 2D"):
            claw = equation_sets()[name]
            a, b, n = states(claw, r), states(claw, r), unit_normals(r, claw.d)
            b = 0.5 * (a + b)                              # mostly subsonic: the star state is used
            fun = eigen.shallow_water if isinstance(claw, ShallowWater) else eigen.euler
            lam_a = np.array([np.diag(fun(a[:, k], n[:, k])[2]) for k in range(K)]).T
            lam_b = np.array([np.diag(fun(b[:, k], n[:, k])[2]) for k in range(K)]).T
            fa, fb = nflux(claw, a, n), nflux(claw, b, n)
            smax = np.maximum(np.abs(lam_a).max(0), np.abs(lam_b).max(0))
            rus = 0.5 * (fa + fb) - 0.5 * smax * (b - a)
            s1, s2 = np.minimum(lam_a.min(0), lam_b.min(0)), np.maximum(lam_a.max(0), lam_b.max(0))
            star = (s2 * fa - s1 * fb + s1 * s2 * (b - a)) / (s2 - s1)
            hll = np.where(s1 >= 0, fa, np.where(s2 <= 0, fb, star))
            self.assertTrue(np.any((s1 < 0) & (s2 > 0)))
            with self.subTest(eq=name):
                np.testing.assert_allclose(RiemannSolver(claw, "rusanov")._numerical_flux(a, b, n), rus,
                                           rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(RiemannSolver(claw, "hll")._numerical_flux(a, b, n), hll,
                                           rtol=1e-11, atol=1e-11)

class P2Jacobian(unittest.TestCase):
    CASES = ("SWE 1D", "SWE 2D", "Euler 1D", "Euler 2D", "quasi-1D Euler")

    def _each(self):
        r = rng()
        sets = equation_sets()
        for name in self.CASES:
            claw = sets[name]
            U, N = states(claw, r), unit_normals(r, claw.d)
            fun = eigen.shallow_water if isinstance(claw, ShallowWater) else eigen.euler
            for k in range(0, K, 4):
                yield name, claw, U[:, k], N[:, k], fun(U[:, k], N[:, k])

    def test_jacobian_vs_finite_difference(self):
        for name, claw, u, n, (B, *_) in self._each():
            with self.subTest(eq=name):
                m = u.size
                step = 1e-6 * np.maximum(np.abs(u), 1.0)
                nn = np.repeat(n[:, None], m, axis=1)
                fd = (nflux(claw, u[:, None] + np.diag(step), nn)
                      - nflux(claw, u[:, None] - np.diag(step), nn)) / (2 * step)
                np.testing.assert_allclose(B, fd, rtol=1e-6, atol=1e-6)

    def test_eigendecomposition(self):
        for name, claw, u, n, (B, V, L, Vi) in self._each():
            with self.subTest(eq=name):
                np.testing.assert_allclose(V @ Vi, np.eye(u.size), atol=1e-10)
                np.testing.assert_allclose(V @ L @ Vi, B, atol=1e-9)
                # eigenvalues are the wave speeds the HLL flux uses
                lo, hi = claw.wave_speeds(u[:, None], n[:, None])
                np.testing.assert_allclose([L.diagonal().min(), L.diagonal().max()],
                                           [lo[0], hi[0]], rtol=1e-12, atol=1e-12)

    def test_scalar_jacobians(self):
        r = rng()
        sets = equation_sets()
        for name in ("advection 1D", "advection 2D", "Burgers"):
            claw = sets[name]
            u, n = states(claw, r), unit_normals(r, claw.d)
            B = u[0] * n[0] if name == "Burgers" else np.sum(claw.beta * n, axis=0)
            fd = (nflux(claw, u + 1e-6, n) - nflux(claw, u - 1e-6, n)) / 2e-6
            with self.subTest(eq=name):
                np.testing.assert_allclose(fd[0], B, rtol=1e-7, atol=1e-8)


class P2Boundary(unittest.TestCase):
    """Eq. (6): for a state satisfying the condition, q^B(q, n) = q and f^B(q, g, n) = f(q, g) n."""

    def _check(self, claw, u, n, bc, qb=None, g=None, gb=0.0):
        if g is None:
            g = np.zeros((u.shape[0], claw.d, u.shape[1]))
        np.testing.assert_allclose(claw.q_boundary(u, n, bc, qb=qb), u, rtol=1e-12, atol=1e-12)
        fv = np.einsum("mdk,dk->mk", claw.flux_visc(u, g), n) if hasattr(claw, "flux_visc") else 0.0
        np.testing.assert_allclose(claw.f_boundary(u, g, n, bc, qb=qb, gb=gb), nflux(claw, u, n) - fv,
                                   rtol=1e-12, atol=1e-11)

    def test_advection(self):
        r = rng()
        for claw in (equation_sets()["advection 1D"], equation_sets()["advection 2D"]):
            u, n = states(claw, r), unit_normals(r, claw.d)
            for bc in ("char", "dbc", "nbc"):
                with self.subTest(bc=bc, d=claw.d):
                    self._check(claw, u, n, bc, qb=u)

    def test_burgers(self):
        r = rng()
        claw = equation_sets()["Burgers"]
        u, n = states(claw, r), np.sign(unit_normals(r, 1))
        for bc in ("char", "dbc", "out"):
            with self.subTest(bc=bc):
                self._check(claw, u, n, bc, qb=u)

    def test_char_selects_upwind_data(self):
        """char: the boundary data enter where characteristics enter (inflow), the interior state
        is kept at outflow; u != q_b here, so a wrong sign cannot hide."""
        r = rng()
        lin = equation_sets()["advection 2D"]
        u, qb, n = states(lin, r), states(lin, r), unit_normals(r, 2)
        inflow = np.sum(lin.beta * n, axis=0) < 0
        np.testing.assert_allclose(lin.q_boundary(u, n, "char", qb=qb), np.where(inflow, qb, u))
        bu = equation_sets()["Burgers"]
        n = np.sign(unit_normals(r, 1))
        u, qb = r.uniform(-2, 2, (1, K)), r.uniform(-2, 2, (1, K))
        inflow = 0.5 * (u + qb) * n < 0                         # Rankine-Hugoniot speed, eq. (16)
        np.testing.assert_allclose(bu.q_boundary(u, n, "char", qb=qb), np.where(inflow, qb, u))
        self.assertTrue(inflow.any() and (~inflow).any())

    def test_shallow_water(self):
        r = rng()
        for name in ("SWE 1D", "SWE 2D"):
            claw = equation_sets()[name]
            u, n = states(claw, r), unit_normals(r, claw.d)
            w = u.copy()
            w[1:] -= np.sum(u[1:] * n, axis=0) * n
            # Flather: consistent when the far field equals the state (rho = rho_e, v = v_e)
            for bc, q, qb in (("in", u, u), ("out", u, None), ("wall", w, None), ("flather", u, u)):
                with self.subTest(eq=name, bc=bc):
                    self._check(claw, q, n, bc, qb=qb)

    def test_shallow_water_wall_is_mirror(self):
        """The wall state reverses the normal velocity and keeps the tangential one."""
        r = rng()
        claw = equation_sets()["SWE 2D"]
        u, n = states(claw, r), unit_normals(r, 2)
        q = claw.q_boundary(u, n, "wall")
        vn, qn = np.sum(u[1:] * n, axis=0), np.sum(q[1:] * n, axis=0)
        np.testing.assert_allclose(qn, -vn, atol=1e-12)
        np.testing.assert_allclose(q[1:] - qn * n, u[1:] - vn * n, atol=1e-12)
        np.testing.assert_allclose(q[0], u[0])

    def test_euler(self):
        r = rng()
        for d, claw in ((1, equation_sets()["Euler 1D"]), (2, equation_sets()["Euler 2D"])):
            n = unit_normals(r, d)
            rho, v, P = 1.3, np.array([0.7, -0.4][:d]), 0.9
            u = np.repeat(claw.to_conservative([rho], v[:, None], [P]), K, axis=1)
            for bc, qb in (("supin", (rho, v, P)), ("subin", (rho, v)), ("subout", (P,)), ("supout", None)):
                with self.subTest(d=d, bc=bc):
                    self._check(claw, u, n, bc, qb=qb)
            vt = v[:, None] - np.sum(v[:, None] * n, axis=0) * n
            w = claw.to_conservative(np.full(K, rho), vt, np.full(K, P))
            for bc, state, qb in (("slipwall", w, None), ("stickwall", u, v)):
                with self.subTest(d=d, bc=bc):
                    self._check(claw, state, n, bc, qb=qb)

    def test_euler_bc_uses_data(self):
        """The boundary data actually enter (the trivial choice q^B = u is useless, Section 2)."""
        claw = equation_sets()["Euler 1D"]
        u = claw.to_conservative(np.ones(4), np.full((1, 4), 0.3), np.ones(4))
        n = np.ones((1, 4))
        qs = claw.q_boundary(u, n, "supin", qb=(2.0, [0.5], 3.0))
        np.testing.assert_allclose(qs, claw.to_conservative([2.0] * 4, np.full((1, 4), 0.5), [3.0] * 4))
        P = claw._prim(claw.q_boundary(u, n, "subout", qb=(0.25,)))[3]
        np.testing.assert_allclose(P, 0.25)

    def test_quasi1d(self):
        claw = equation_sets()["quasi-1D Euler"]
        rho, v, P = 1.1, 0.4, 0.8
        u = claw.A * claw.to_conservative(np.full(K, rho), np.full((1, K), v), np.full(K, P))
        n = np.where(np.arange(K) % 2, 1.0, -1.0)[None]
        for bc in ("subin", "subout"):
            with self.subTest(bc=bc):
                self._check(claw, u, n, bc, qb=(rho, [v], P))


class _ODE:
    def __init__(self, f):
        self.f = f

    def solve_F(self, Q):
        return self.f(Q)


class _State:
    Q = None


def integrator_order(kind, f, q0, exact, T=1.0, levels=(20, 40, 80)):
    err = []
    for n in levels:
        s = _State()
        s.Q = np.array(q0, dtype=float)
        st = TimeStepper(s, _ODE(f), type=kind)
        for _ in range(n):
            st.advance_time_step(T / n)
        err.append(np.abs(s.Q - exact).max())
    return np.log2(err[-2] / err[-1])


class P2TimeIntegrator(unittest.TestCase):
    def test_order_scalar(self):
        """q' = -q^2, q(0) = 1: exact 1 / (1 + t)."""
        for kind, p in (("rk1", 1), ("explicit_euler", 1), ("rk3", 3), ("rk4", 4)):
            with self.subTest(scheme=kind):
                self.assertAlmostEqual(integrator_order(kind, lambda Q: -Q * Q, [[1.0]], 0.5), p, delta=0.15)

    def test_order_system(self):
        """Harmonic oscillator (a system, catches mixed-up stages/components)."""
        A = np.array([[0.0, 1.0], [-1.0, 0.0]])
        ex = np.array([[np.cos(1.0)], [-np.sin(1.0)]])
        for kind, p in (("rk1", 1), ("rk3", 3), ("rk4", 4)):
            with self.subTest(scheme=kind):
                self.assertAlmostEqual(integrator_order(kind, lambda Q: A @ Q, [[1.0], [0.0]], ex), p,
                                       delta=0.15)

    def test_rk_exact_for_polynomials(self):
        """RK of order p integrates q' = t^(p-1) (written autonomously) exactly in one step."""
        for kind, p in (("rk3", 3), ("rk4", 4)):
            s = _State()
            s.Q = np.array([[0.0], [0.0]])             # (time, q)
            st = TimeStepper(s, _ODE(lambda Q: np.vstack([np.ones((1, 1)), Q[:1] ** (p - 1)])), type=kind)
            st.advance_time_step(0.7)
            with self.subTest(scheme=kind):
                self.assertAlmostEqual(s.Q[1, 0], 0.7 ** p / p, places=14)


class P2Conservation(unittest.TestCase):
    def _claws(self):
        m1, m2 = line(periodic=True), square(periodic=True)
        m1n = build_1d_cartesian_mesh(stretched(K, 1.05), periodic=True)
        return (LinearAdvectionDiffusion(m1, beta=[1.0]), Burgers(m1), ShallowWater(m1, grav=1.0),
                Euler(m1), ShallowWater(m2, grav=9.8), Euler(m2), Burgers(m1n), Euler(m1n),
                LinearAdvectionDiffusion(m1n, beta=lambda x: (1 + 0.5 * np.sin(2 * np.pi * x) ** 2)[None], nu=0.01),
                LinearAdvectionDiffusion(m2, beta=lambda x, y: np.array(
                    [np.sin(2 * np.pi * y), np.cos(2 * np.pi * x)])))

    def test_rhs_sums_to_zero(self):
        """Periodic meshes: sum_i V_i R_i(Q) = 0 for random Q (every face flux cancels in pairs)."""
        r = rng()
        for p in (1, 2):
            for claw in self._claws():
                if isinstance(claw, ShallowWater) and claw.d == 2:
                    continue
                Q = states(claw, r, claw.ncells)
                with self.subTest(eq=type(claw).__name__, d=claw.d, p=p, ncells=claw.ncells):
                    rhs = RiemannSolver(claw, "hll" if claw.n_vars > 1 else "rusanov", p=p).solve_F(Q)
                    tot = (rhs * claw.cell_volumes).sum(axis=1)
                    np.testing.assert_allclose(tot, 0.0, atol=1e-12 * max(1.0, np.abs(rhs).max()))

    def test_discrete_conservation(self):
        """Periodic problems conserve every component to round-off (p = 1 and 2)."""
        r = rng()
        for p in (1, 2):
            for claw in self._claws():
                with self.subTest(eq=type(claw).__name__, d=claw.d, p=p, ncells=claw.ncells):
                    Q = states(claw, r)[:, :claw.ncells]
                    if claw.n_vars > 1:
                        Q = 0.9 * Q.mean(axis=1, keepdims=True) + 0.1 * Q
                    claw.set_initial_condition(Q)
                    st = TimeStepper(claw, RiemannSolver(claw, type="hll" if claw.n_vars > 1 else "rusanov",
                                                         p=p), type="rk4", cfl=0.4)
                    V = claw.cell_volumes
                    before = (claw.Q * V).sum(axis=1)
                    for _ in range(10):
                        st.advance_time_step(st.compute_minimum_dt())
                    scale = (np.abs(claw.Q) * V).sum(axis=1).max()
                    np.testing.assert_allclose((claw.Q * V).sum(axis=1), before, atol=1e-12 * scale)


class P2TimeStep(unittest.TestCase):
    def test_eq73(self):
        """dt = cfl / max_cells sum_k (S_k / dx_k + 2 nu / dx_k^2), checked by hand."""
        mesh = build_cartesian_mesh([stretched(6, 1.3), stretched(5, 0.8)], periodic=True)
        beta = np.array([[0.7], [-1.9]])
        for nu in (0.0, 0.03):
            claw = LinearAdvectionDiffusion(mesh, beta=beta, nu=nu)
            dx, dy = mesh.cell_widths
            rate = 0.7 / dx + 1.9 / dy + 2 * nu / dx ** 2 + 2 * nu / dy ** 2
            with self.subTest(nu=nu):
                self.assertAlmostEqual(TimeStepper(claw, RiemannSolver(claw), cfl=0.37).compute_minimum_dt(),
                                       0.37 / rate.max(), places=14)
        claw = Burgers(line(10))
        claw.set_initial_condition(lambda x: -3.0 + x)
        self.assertAlmostEqual(TimeStepper(claw, RiemannSolver(claw), cfl=0.5).compute_minimum_dt(),
                               0.5 * 0.1 / 2.95, places=14)       # |q| at the first cell center


# ---------------------------------------------------------------- Part 2 regressions
def run_T1(n, p=1, slope="minmod"):
    mesh = line(n, periodic=True)
    claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
    claw.set_initial_condition(cell_avg_1d(lambda x: np.sin(2 * np.pi * x), mesh)[None])
    march(TimeStepper(claw, RiemannSolver(claw, p=p, slope_method=slope), type="rk4", cfl=0.4), 1.0)
    return l1(claw.Q[0], cell_avg_1d(lambda x: np.sin(2 * np.pi * x), mesh), mesh.cell_volumes)


def run_T8(n):
    mesh = line(n, -1.0, 1.0, periodic=True)
    claw = Burgers(mesh)
    claw.set_initial_condition(lambda x: np.where((-0.2 <= x) & (x <= 0.2), 1.0, 0.0))
    st = TimeStepper(claw, RiemannSolver(claw), type="rk4", cfl=0.4)
    march(st, 0.4, lambda: 0.4 * 2.0 / n)
    t = 0.4
    x = mesh.cell_centers[0]
    ex = np.select([x <= -0.2, x <= -0.2 + t, x <= 0.2 + 0.5 * t], [0.0, (x + 0.2) / t, 1.0], default=0.0)
    return l1(claw.Q[0], ex, mesh.cell_volumes)


def run_T14(n):
    mesh = line(n)
    claw = Euler(mesh, gamma=GAMMA)
    x = mesh.cell_centers[0]
    claw.set_state(np.where(x < 0.5, 1.0, 0.125), 0.0, np.where(x < 0.5, 1.0, 0.1))
    st = TimeStepper(claw, RiemannSolver(claw, type="hll"), type="rk4", cfl=0.4)
    march(st, 0.2, lambda: 0.4 / n / 1.9)
    rho, u, P = sod_exact(0.2, x)
    return l1(claw.Q[0], rho, mesh.cell_volumes)


class P2Regression(unittest.TestCase):
    """Coarse runs: stored L1 error (to 1 %) and a bound against the exact solution."""
    STORED = {"T1": 2.476999e-1, "T8": 3.698121e-2, "T14": 2.889218e-2}

    def _cmp(self, key, err, bound):
        self.assertLess(err, bound, f"{key}: L1 error {err:.4e} above {bound}")
        ref = self.STORED[key]
        self.assertLess(abs(err - ref), 0.01 * ref, f"{key}: L1 = {err:.6e}, stored {ref:.6e}")

    def test_T1(self):
        self._cmp("T1", run_T1(40), 0.3)

    def test_T8(self):
        self._cmp("T8", run_T8(60), 0.06)

    def test_T14(self):
        self._cmp("T14", run_T14(60), 0.04)


# ====================================================================
# PART 3: second order, inviscid, Cartesian
# ====================================================================
class P3Reconstruction(unittest.TestCase):
    def _meshes(self):
        yield "uniform 1D", line(12)
        yield "stretched 1D", build_1d_cartesian_mesh(stretched(12, 1.2))
        yield "uniform 2D", square(7, 6)
        yield "stretched 2D", build_cartesian_mesh([stretched(7, 1.25), stretched(6, 0.85)])

    def test_linear_field_exact(self):
        """Face values of a linear field are exact: interior cells for both slope methods, and
        every cell (one-sided boundary stencils) for the unlimited method."""
        for name, mesh in self._meshes():
            a = np.array([1.7, -0.6])[:mesh.dim]
            Q = (0.3 + a @ mesh.cell_centers)[None]
            interior = (mesh.neighbor_cell >= 0).all(axis=0)
            fc = mesh.face_centers
            for slope in ("minmod", "unlim_MUSCL"):
                faces = Reconstruct.reconstruct(Q, mesh, 2, slope)
                cells = interior if slope == "minmod" else np.ones(mesh.ncells, bool)
                self.assertEqual(faces.shape, (1, mesh.nfaces, mesh.ncells))
                for f in range(mesh.nfaces):          # faces 0..d-1 lower, d..2d-1 upper (x0, x1, ...)
                    with self.subTest(mesh=name, slope=slope, face=f):
                        exact = 0.3 + a @ fc[:, f, :]
                        np.testing.assert_allclose(faces[0, f, cells], exact[cells], atol=1e-12)

    def test_rhs_second_order_consistent(self):
        """p = 2 (unlimited): R(Q) of a periodic sine wave approximates -beta q_x at second order
        (catches wrong face pairing in the solver, which keeps first order or worse)."""
        errs = []
        for n in (16, 32):
            mesh = line(n, periodic=True)
            claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
            Q = cell_avg_1d(lambda x: np.sin(2 * np.pi * x), mesh)[None]
            e = mesh.grid_coords[0]
            exact = -(np.sin(2 * np.pi * e[1:]) - np.sin(2 * np.pi * e[:-1])) / np.diff(e)
            errs.append(np.abs(RiemannSolver(claw, p=2, slope_method="unlim_MUSCL").solve_F(Q)[0] - exact).max())
        self.assertGreater(np.log2(errs[0] / errs[1]), 1.9, errs)

    def test_first_order_is_cell_value(self):
        mesh = square(5, 4)
        Q = rng().normal(size=(3, mesh.ncells))
        faces = Reconstruct.reconstruct(Q, mesh, 1)
        self.assertEqual(faces.shape, (3, mesh.nfaces, mesh.ncells))
        for f in range(mesh.nfaces):
            np.testing.assert_array_equal(faces[:, f], Q)

    @staticmethod
    def _slopes_1d(q, mesh, method):
        """Slope of the reconstruction in each cell of a 1D mesh, from its two face values."""
        faces = Reconstruct.reconstruct(q, mesh, 2, method)
        return (faces[:, 1] - faces[:, 0]) / mesh.cell_widths[0]

    def test_limiter_smooth_monotone(self):
        """Limited slope = unlimited slope on linear data; on smooth monotone data it lies between
        the one-sided slopes, has their sign, and is within O(h) of the centered slope."""
        mesh = line(40)
        x, h = mesh.cell_centers[0][None], 1 / 40
        lin = 2.5 * x - 1.0
        np.testing.assert_allclose(self._slopes_1d(lin, mesh, "minmod")[0, 1:-1],
                                   self._slopes_1d(lin, mesh, "unlim_MUSCL")[0, 1:-1], atol=1e-10)
        sm = np.exp(2 * x)
        s = self._slopes_1d(sm, mesh, "minmod")[0, 1:-1]
        a = (sm[0, 1:-1] - sm[0, :-2]) / h
        b = (sm[0, 2:] - sm[0, 1:-1]) / h
        self.assertTrue(np.all((s >= np.minimum(a, b) - 1e-9) & (s <= np.maximum(a, b) + 1e-9)))
        self.assertTrue(np.all(s > 0))
        c = self._slopes_1d(sm, mesh, "unlim_MUSCL")[0, 1:-1]
        self.assertLess(np.abs(s - c).max(), 4 * np.exp(2) * h * 2)
        np.testing.assert_allclose(s, np.minimum(a, b), rtol=1e-9)   # minmod picks the smaller

    def test_limiter_zero_at_extremum(self):
        mesh = line(40)
        x = mesh.cell_centers[0][None]
        for q in (np.sin(2 * np.pi * x), -np.abs(x - 0.5), np.where(x > 0.5, 1.0, 0.0)):
            s = self._slopes_1d(q, mesh, "minmod")[0]
            ext = np.zeros(40, bool)
            ext[1:-1] = ((q[0, 1:-1] - q[0, :-2]) * (q[0, 2:] - q[0, 1:-1])) <= 0
            np.testing.assert_allclose(s[ext], 0.0, atol=1e-10)
        # also: no new extrema in the face values (the limiter keeps them within the neighbours)
        q = rng().normal(size=(1, 30))
        mesh = line(30, periodic=True)
        faces = Reconstruct.reconstruct(q, mesh, 2)
        lo = np.minimum(np.minimum(np.roll(q, 1), q), np.roll(q, -1))
        hi = np.maximum(np.maximum(np.roll(q, 1), q), np.roll(q, -1))
        for f in (0, 1):
            self.assertTrue(np.all((faces[:, f] >= lo - 1e-14) & (faces[:, f] <= hi + 1e-14)))

    def test_2d_axes_not_mixed(self):
        """x-slopes use x-neighbours only: a field varying only in y has zero x-slope."""
        mesh = square(6, 5, periodic=True)
        Q = np.sin(2 * np.pi * mesh.cell_centers[1])[None]
        faces = Reconstruct.reconstruct(Q, mesh, 2, "unlim_MUSCL")      # faces: x-, y-, x+, y+
        np.testing.assert_allclose(faces[:, 0], Q, atol=1e-14)
        np.testing.assert_allclose(faces[:, 2], Q, atol=1e-14)
        self.assertGreater(np.abs(faces[:, 3] - Q).max(), 0.1)

    def test_no_wraparound_on_nonperiodic_mesh(self):
        """A boundary cell's slope never uses the cell at the opposite end of the domain."""
        mesh = line(6)
        Q = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 0.5]])
        faces = Reconstruct.reconstruct(Q, mesh, 2, "minmod")
        # no neighbour on one side: minmod falls back to constant extrapolation
        self.assertAlmostEqual(faces[0, 1, 0], Q[0, 0], places=13)
        self.assertAlmostEqual(faces[0, 0, 5], Q[0, 5], places=13)
        # unlimited: one-sided slope from the quadratic through the three nearest cells
        faces = Reconstruct.reconstruct(Q, mesh, 2, "unlim_MUSCL")
        xc, h = mesh.cell_centers[0], mesh.cell_widths[0]
        for cell, idx, face, sign in ((0, [0, 1, 2], 1, 1.0), (5, [3, 4, 5], 0, -1.0)):
            slope = np.polyval(np.polyder(np.polyfit(xc[idx], Q[0, idx], 2)), xc[cell])
            self.assertAlmostEqual(faces[0, face, cell], Q[0, cell] + sign * 0.5 * h[cell] * slope, places=10)


def total_variation(q):
    return float(np.abs(np.diff(np.r_[q, q[:1]])).sum())


def t2_ic(x):
    return np.select([(-0.8 <= x) & (x <= -0.6), (-0.4 <= x) & (x <= -0.2), (0 <= x) & (x <= 0.2),
                      (0.4 <= x) & (x <= 0.6)],
                     [np.exp(-np.log(2) * (x + 0.7) ** 2 / 0.0009), 1.0, 1 - np.abs(10 * (x - 0.1)),
                      np.sqrt(np.maximum(1 - 100 * (x - 0.5) ** 2, 0.0))], default=0.0)


class P3TVD(unittest.TestCase):
    def test_T2_total_variation_does_not_grow(self):
        """MUSCL-minmod with forward Euler (CFL 0.4) is TVD: TV never increases from one step to the next."""
        mesh = line(100, -1, 1, periodic=True)
        claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
        claw.set_initial_condition(t2_ic)
        st = TimeStepper(claw, RiemannSolver(claw, p=2), type="rk1", cfl=0.4)
        tv = total_variation(claw.Q[0])
        for k in range(150):
            st.advance_time_step(0.4 * 0.02)
            new = total_variation(claw.Q[0])
            self.assertLessEqual(new, tv + 1e-12, f"TV grew at step {k}: {tv} -> {new}")
            tv = new

    def test_T2_rk3_rk4_no_new_extrema(self):
        """With rk3/rk4 the solution stays within the initial bounds [0, 1]."""
        for kind in ("rk3", "rk4"):
            mesh = line(100, -1, 1, periodic=True)
            claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
            claw.set_initial_condition(t2_ic)
            st = TimeStepper(claw, RiemannSolver(claw, p=2), type=kind, cfl=0.4)
            for _ in range(60):
                st.advance_time_step(0.4 * 0.02)
            with self.subTest(scheme=kind):
                self.assertGreater(claw.Q.min(), -1e-3)
                self.assertLess(claw.Q.max(), 1 + 1e-3)

    def test_unlimited_is_not_tvd(self):
        """Sanity check of the test above: without the limiter TV does grow (the test can fail)."""
        mesh = line(100, -1, 1, periodic=True)
        claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
        claw.set_initial_condition(t2_ic)
        st = TimeStepper(claw, RiemannSolver(claw, p=2, slope_method="unlim_MUSCL"), type="rk1", cfl=0.4)
        tv0 = total_variation(claw.Q[0])
        for _ in range(20):
            st.advance_time_step(0.008)
        self.assertGreater(total_variation(claw.Q[0]), tv0 + 1e-3)


class P3Regression(unittest.TestCase):
    STORED_MINMOD_32 = 6.0244e-2

    def test_T1_order_unlimited(self):
        """Observed order of accuracy on T1 between two coarse grids is at least 1.9."""
        e1, e2 = run_T1(24, 2, "unlim_MUSCL"), run_T1(48, 2, "unlim_MUSCL")
        self.assertGreaterEqual(np.log2(e1 / e2), 1.9)

    def test_T1_minmod(self):
        """Minmod clips the extrema of the sine, so the coarse-grid order is lower (about 1.3);
        regression on its stored error and on the order being clearly above first order."""
        e1, e2 = run_T1(32, 2), run_T1(64, 2)
        self.assertLess(abs(e1 - self.STORED_MINMOD_32), 0.01 * self.STORED_MINMOD_32, f"{e1:.6e}")
        self.assertGreater(np.log2(e1 / e2), 1.2)


# ====================================================================
# PART 4: first order, inviscid, non-Cartesian
# ====================================================================
class P4MeshSanity(unittest.TestCase):
    AREAS = {"rectangle0cfg0": 36.0, "regpoly0cfg2": 2.5 * np.sin(2 * np.pi / 5)}
    PERIMETERS = {"rectangle0cfg0": 24.0, "regpoly0cfg2": 10 * np.sin(np.pi / 5)}

    def test_every_provided_mesh(self):
        meshes = provided_meshes()
        self.assertGreaterEqual(len(meshes), 30)
        for name, load in meshes:
            mesh = load()
            with self.subTest(mesh=name):
                self._sanity(mesh, name)

    def test_one_mesh_per_family(self):
        """Coarsest mesh of each family (fast subset of the test above)."""
        for name, load in provided_meshes():
            if "nref0" in name and name.endswith(".mat"):
                with self.subTest(mesh=name):
                    self._sanity(load(), name)

    def _sanity(self, mesh, name):
        V, A, N = mesh.cell_volumes, mesh.face_areas, mesh.face_normals
        self.assertTrue(np.all(V > 0), "non-positive cell area")
        self.assertTrue(np.all(A > 0), "non-positive face length")
        np.testing.assert_allclose(np.linalg.norm(N, axis=0), 1.0, atol=1e-12)
        # outward: normal points from the cell center to the face center
        out = np.sum(N * (mesh.face_centers - mesh.cell_centers[:, None]), axis=0)
        self.assertTrue(np.all(out > 0), "inward-pointing normal")
        # closed cells: sum of n |f| = 0
        closure = np.einsum("dfk,fk->dk", N, A)
        self.assertLess(np.abs(closure).max(), 1e-12 * A.max() + 1e-14)
        # cell areas sum to the domain area = (1/2) closed integral of x.n over the boundary
        b = mesh.neighbor_cell < 0
        bnd = 0.5 * np.sum(np.sum(N * mesh.face_centers, axis=0)[b] * A[b]) if mesh.dim == 2 else None
        np.testing.assert_allclose(V.sum(), bnd, rtol=1e-11)
        key = name.split("-")[0]
        if key in self.AREAS:
            np.testing.assert_allclose(V.sum(), self.AREAS[key], rtol=1e-8)
        # neighbour symmetry: the face seen from the other side is the same face
        f, c = np.nonzero(~b)
        j, g = mesh.neighbor_cell[f, c], mesh.neighbor_face[f, c]
        np.testing.assert_array_equal(mesh.neighbor_cell[g, j], c)
        np.testing.assert_allclose(N[:, g, j], -N[:, f, c], atol=1e-12)
        np.testing.assert_allclose(A[g, j], A[f, c], rtol=1e-12)
        # face length = distance between the face's two nodes; perimeters of known domains
        fx = mesh.node_coords[:, mesh.cell_nodes[mesh.face_nodes]]          # (d, 2, nfaces, ncells)
        np.testing.assert_allclose(A, np.linalg.norm(fx[:, 0] - fx[:, 1], axis=0), rtol=1e-12)
        if key in self.PERIMETERS:
            np.testing.assert_allclose(A[b].sum(), self.PERIMETERS[key], rtol=1e-8)
        # every boundary face carries a label, no interior face does
        self.assertTrue(np.all(mesh.boundary_labels[b] >= 1))
        self.assertTrue(np.all(mesh.boundary_labels[~b] == -1))


def as_unstructured(cart):
    """The same cells as a generic hcube Mesh (neighbours matched by nodes, no grid)."""
    return Mesh("hcube", cart.node_coords, cart.cell_nodes, cart.boundary_labels)


class P4Unstructured(unittest.TestCase):
    def test_cartesian_as_unstructured_reproduces_cartesian(self):
        """Unstructured code path on a Cartesian mesh = Cartesian code to round-off (rhs and a run)."""
        r = rng()
        cart = build_cartesian_mesh([stretched(7, 1.1), stretched(5, 0.9)])
        uns = as_unstructured(cart)
        self.assertFalse(uns.is_cartesian)
        cases = (
            (lambda m: LinearAdvectionDiffusion(m, beta=np.array([[0.8], [-0.5]])), {1: ("char", 0.3), 2: ("char", -0.2), 3: ("char", 0.0), 4: ("char", 0.1)}, "rusanov"),
            (lambda m: ShallowWater(m, grav=9.8), {1: ("in", [2.0, 0.3, 0.0]), 2: ("wall", None), 3: ("out", None), 4: ("wall", None)}, "hll"),
            (lambda m: Euler(m), {1: ("supin", (1.0, [2.0, 0.1], 0.5)), 2: ("slipwall", None), 3: ("supout", None), 4: ("subout", (0.6,))}, "hll"),
        )
        for make, bc, flux in cases:
            a, b = make(cart), make(uns)
            Q = states(a, r, a.ncells)
            if a.n_vars > 1:
                Q = 0.8 * Q.mean(axis=1, keepdims=True) + 0.2 * Q
            a.set_initial_condition(Q)
            b.set_initial_condition(Q.copy())
            sa, sb = RiemannSolver(a, flux, bc), RiemannSolver(b, flux, bc)
            with self.subTest(eq=type(a).__name__):
                np.testing.assert_allclose(sb.solve_F(b.Q), sa.solve_F(a.Q), rtol=1e-13, atol=1e-13)
                ta, tb = TimeStepper(a, sa, "rk3", 0.4), TimeStepper(b, sb, "rk3", 0.4)
                for _ in range(5):
                    dt = ta.compute_minimum_dt()
                    ta.advance_time_step(dt)
                    tb.advance_time_step(dt)
                np.testing.assert_allclose(b.Q, a.Q, rtol=1e-12, atol=1e-13)

    def test_T21_closed_wall_conservation(self):
        """Explosion in the pentagon, all slip walls: mass and energy conserved to round-off."""
        mesh = provided("regpoly0cfg2-simp-nref1p1.mat")
        claw = Euler(mesh, gamma=GAMMA)
        inside = ((mesh.cell_centers[0] - 0.3) ** 2 + (mesh.cell_centers[1] - 0.3) ** 2) <= 0.2 ** 2
        claw.set_state(np.where(inside, 1.0, 0.125), np.zeros(2), np.where(inside, 1.0, 0.1))
        st = TimeStepper(claw, RiemannSolver(claw, "hll", {k: ("slipwall", None) for k in range(1, 6)}), "rk4", 0.4)
        V = mesh.cell_volumes
        before = (claw.Q * V).sum(axis=1)
        for _ in range(15):
            st.advance_time_step(st.compute_minimum_dt())
        after = (claw.Q * V).sum(axis=1)
        for i in (0, 3):                                      # mass, energy
            self.assertLess(abs(after[i] - before[i]), 1e-13 * abs(before[i]))
        self.assertGreater(np.abs(claw.Q[1:3]).max(), 1e-3)    # something actually happened
        self.assertTrue(np.all(claw._prim(claw.Q)[3] > 0) and np.all(claw.Q[0] > 0))

    def test_freestream_preservation_unstructured(self):
        """A uniform flow is an exact steady state on the ND logo mesh (needs closed cells + consistent BCs)."""
        mesh = provided("nd0-simp-nref0p1.mat")
        rho, v, P = 1.0, [0.5, -0.3], 1.0 / GAMMA
        for bc_name, qb in (("supin", (rho, v, P)), ("supout", None), ("subin", (rho, v)), ("subout", (P,))):
            claw = Euler(mesh, gamma=GAMMA)
            claw.set_state(rho, np.array(v), P)
            for flux in ("rusanov", "hll"):
                with self.subTest(bc=bc_name, flux=flux):
                    rhs = RiemannSolver(claw, flux, {k: (bc_name, qb) for k in (1, 2, 3)}).solve_F(claw.Q)
                    self.assertLess(np.abs(rhs).max(), 1e-10)


def t4_build(mesh):
    claw = LinearAdvectionDiffusion(mesh, beta=np.array([[1.0], [1.0]]) / np.sqrt(2))
    claw.set_initial_condition(lambda x, y: np.exp(-0.5 * (x ** 2 + y ** 2)))
    bc = {k: ("char", 0.0) for k in (1, 2, 3, 4)}
    return claw, TimeStepper(claw, RiemannSolver(claw, "rusanov", bc), "rk4", 0.4)


class P4Regression(unittest.TestCase):
    STORED_T4 = 1.572411e-2

    def test_T4_coarsest_mesh(self):
        """T4 on the coarsest provided rectangle mesh (char BCs with q_b = 0), up to t = 1."""
        mesh = provided("rectangle0cfg0-simp-nref0p1.mat")
        claw, st = t4_build(mesh)
        march(st, 1.0)
        b = 1 / np.sqrt(2)
        x, y = mesh.cell_centers
        err = l1(claw.Q[0], np.exp(-0.5 * ((x - b) ** 2 + (y - b) ** 2)), mesh.cell_volumes)
        self.assertLess(err, 0.03)
        self.assertLess(abs(err - self.STORED_T4), 0.01 * self.STORED_T4, f"T4 L1 = {err:.6e}")


# ====================================================================
# PART 5: second order, viscous, Cartesian
# ====================================================================
def visc_rhs(claw, solver_kw, Q):
    """Viscous part of the right-hand side: rhs(mu or nu) - rhs(0)."""
    s = RiemannSolver(claw, **solver_kw)
    full = s.solve_F(Q)
    if isinstance(claw, NavierStokes):
        mu = claw.mu
        claw.mu = 0.0
        inv = s.solve_F(Q)
        claw.mu = mu
    else:
        nu = claw.nu
        claw.nu = 0.0
        inv = s.solve_F(Q)
        claw.nu = nu
    return full - inv


def ref_ns_visc_flux(rho, v, P, grho, gv, gP, mu, Pr, gamma=GAMMA):
    """Independent NS viscous flux from primitive variables and their gradients.
    v (d, k), gv (d, d, k) with gv[i, j] = d_j v_i. Returns (d + 2, d, k)."""
    d = v.shape[0]
    div = np.einsum("ii...->...", gv)
    tau = mu * (gv + np.swapaxes(gv, 0, 1) - 2 / 3 * div * np.eye(d)[..., None])
    ge = (gP / rho - P * grho / rho ** 2) / (gamma - 1)       # grad of e = P / ((gamma - 1) rho)
    pi = -gamma * mu / Pr * ge
    out = np.zeros((d + 2, d) + rho.shape)
    out[1:-1] = tau
    out[-1] = np.einsum("i...,ij...->j...", v, tau) - pi
    return out


class P5Gradients(unittest.TestCase):
    def test_scalar_face_gradient_linear(self):
        """Two-point face gradients are exact for a linear field: the diffusive flux is constant,
        so the viscous rhs vanishes in the interior (uniform and stretched, 1D and 2D)."""
        for mesh in (line(10), build_1d_cartesian_mesh(stretched(10, 1.3)),
                     square(6, 5), build_cartesian_mesh([stretched(6, 1.3), stretched(5, 0.7)])):
            claw = LinearAdvectionDiffusion(mesh, beta=np.zeros((mesh.dim, 1)), nu=0.7)
            a = np.array([1.3, -2.1])[:mesh.dim]
            Q = (0.2 + a @ mesh.cell_centers)[None]
            rhs = visc_rhs(claw, {}, Q)
            interior = (mesh.neighbor_cell >= 0).all(axis=0)
            with self.subTest(dim=mesh.dim, uniform=np.ptp(mesh.cell_volumes) < 1e-14):
                self.assertLess(np.abs(rhs[0, interior]).max(), 1e-10)

    def _ns_linear(self, mesh):
        claw = NavierStokes(mesh, gamma=GAMMA, mu=0.3, Pr=0.72)
        x, y = mesh.cell_centers
        # conservative variables linear in x, y: their gradient is a known constant
        A = np.array([[0.1, 0.2], [0.3, -0.5], [0.1, 0.4], [0.2, -0.1]])
        b = np.array([1.2, 0.1, -0.2, 3.0])
        claw.set_initial_condition(b[:, None] + A @ mesh.cell_centers)
        g = mesh.to_grid(np.arange(mesh.ncells))
        deep = np.zeros(mesh.ncells, bool)                       # two cells away from the boundary
        deep[g[2:-2, 2:-2].ravel()] = True
        return claw, A, deep

    def _face_gradient_error(self, mesh):
        """Max error of the face gradients the solver hands to flux_visc (spied on), over faces
        between two cells away from the boundary."""
        claw, A, deep = self._ns_linear(mesh)
        seen = []
        orig = claw.flux_visc
        claw.flux_visc = lambda u, g: (seen.append(np.array(g)), orig(u, g))[1]
        RiemannSolver(claw, "hll").solve_F(claw.Q)
        self.assertEqual(len(seen), mesh.nfaces)
        err = 0.0
        for f, g in enumerate(seen):
            nb = mesh.neighbor_cell[f]
            sel = deep & (nb >= 0) & deep[np.maximum(nb, 0)]
            err = max(err, np.abs(g[:, :, sel] - A[:, :, None]).max())
        return err

    def test_ns_face_gradient_linear_uniform(self):
        self.assertLess(self._face_gradient_error(square(8, 8)), 1e-12)

    def test_ns_face_gradient_linear_stretched(self):
        self.assertLess(self._face_gradient_error(
            build_cartesian_mesh([stretched(9, 1.3), stretched(9, 0.75)])), 1e-10)

    def test_ns_constant_stress_divergence_free(self):
        """Constant density and pressure, linear velocity: constant stress, so the viscous
        momentum residual vanishes in the interior (uniform and stretched)."""
        for mesh in (square(8, 8), build_cartesian_mesh([stretched(9, 1.3), stretched(9, 0.75)])):
            claw = NavierStokes(mesh, gamma=GAMMA, mu=0.3, Pr=0.72)
            x, y = mesh.cell_centers
            claw.set_state(1.2, np.array([0.3 * x - 0.5 * y, 0.1 * x + 0.4 * y]), 1.0)
            rhs = visc_rhs(claw, {"type": "hll"}, claw.Q)
            _, _, deep = self._ns_linear(mesh)
            with self.subTest(uniform=np.ptp(mesh.cell_volumes) < 1e-14):
                self.assertLess(np.abs(rhs[1:3, deep]).max(), 1e-12)

    def test_green_gauss_uniform_exact(self):
        mesh = square(6, 6)
        claw = NavierStokes(mesh, mu=0.1)
        x, y = mesh.cell_centers
        claw.set_state(1.0 + 0.1 * x + 0.2 * y, np.array([0.3 * x, 0.4 * y]), 1.0)
        G = RiemannSolver(claw)._cell_gradients(claw.Q)
        interior = (mesh.neighbor_cell >= 0).all(axis=0)
        np.testing.assert_allclose(G[0, 0, interior], 0.1, atol=1e-12)
        np.testing.assert_allclose(G[0, 1, interior], 0.2, atol=1e-12)


class P5ViscousMMS(unittest.TestCase):
    def test_scalar_viscous_flux_second_order(self):
        """-div(nu grad q) of q = sin(2 pi x) cos(2 pi y): viscous rhs vs exact cell average,
        uniform and smoothly stretched periodic meshes, order >= 1.9."""
        def cart(n, stretch):
            e = np.linspace(0, 1, n + 1)
            if stretch:
                e = e + 0.04 * np.sin(2 * np.pi * e)
            return build_cartesian_mesh([e, e], periodic=True)

        nu = 0.37
        for stretch in (False, True):
            errs = []
            for n in (24, 48):
                mesh = cart(n, stretch)
                claw = LinearAdvectionDiffusion(mesh, beta=np.zeros((2, 1)), nu=nu)
                ex, ey = mesh.grid_coords
                # exact cell averages of q and of nu * laplacian(q) (separable)
                Sx = (np.cos(2 * np.pi * ex[:-1]) - np.cos(2 * np.pi * ex[1:])) / (2 * np.pi * np.diff(ex))
                Cy = (np.sin(2 * np.pi * ey[1:]) - np.sin(2 * np.pi * ey[:-1])) / (2 * np.pi * np.diff(ey))
                Q = mesh.from_grid(np.outer(Sx, Cy)[None])
                lap = -8 * np.pi ** 2 * nu * Q
                rhs = visc_rhs(claw, {}, Q)
                errs.append(np.abs(rhs - lap).max())
            with self.subTest(stretched=stretch):
                self.assertGreaterEqual(np.log2(errs[0] / errs[1]), 1.9, f"errors {errs}")

    def test_ns_viscous_flux_second_order(self):
        """div f_visc for a manufactured smooth periodic NS state, against an independent
        implementation of the viscous flux differentiated to O(1e-10); order >= 1.8."""
        mu, Pr = 0.05, 0.72
        tp = 2 * np.pi

        def prim(x, y):
            rho = 1.0 + 0.2 * np.sin(tp * x) * np.cos(tp * y)
            v = np.array([0.3 * np.sin(tp * y) + 0.1 * np.cos(tp * x), 0.2 * np.cos(tp * x + 0.3) * np.sin(tp * y)])
            P = 1.0 + 0.1 * np.cos(tp * (x + y))
            return rho, v, P

        def flux(x, y, h=1e-4):
            rho, v, P = prim(x, y)
            dx = lambda f: (f(x + h, y) - f(x - h, y)) / (2 * h)
            dy = lambda f: (f(x, y + h) - f(x, y - h)) / (2 * h)
            comps = [lambda a, b: prim(a, b)[0], lambda a, b: prim(a, b)[1][0],
                     lambda a, b: prim(a, b)[1][1], lambda a, b: prim(a, b)[2]]
            G = [(dx(f), dy(f)) for f in comps]
            grho, gP = np.array(G[0]), np.array(G[3])
            gv = np.array([G[1], G[2]])
            return ref_ns_visc_flux(rho, v, P, grho, gv, gP, mu, Pr)

        def div_exact(x, y, h=1e-3):
            # 4th-order central differences of the flux
            d1 = (-flux(x + 2 * h, y)[:, 0] + 8 * flux(x + h, y)[:, 0] - 8 * flux(x - h, y)[:, 0]
                  + flux(x - 2 * h, y)[:, 0]) / (12 * h)
            d2 = (-flux(x, y + 2 * h)[:, 1] + 8 * flux(x, y + h)[:, 1] - 8 * flux(x, y - h)[:, 1]
                  + flux(x, y - 2 * h)[:, 1]) / (12 * h)
            return d1 + d2

        errs = []
        for n in (10, 20):
            mesh = build_uniform_cartesian_mesh([0, 0], [1, 1], [n, n], periodic=True)
            claw = NavierStokes(mesh, gamma=GAMMA, mu=mu, Pr=Pr)
            x, y = mesh.cell_centers
            rho, v, P = prim(x, y)
            Q = claw.to_conservative(rho, v, P)
            ex = div_exact(x, y)
            errs.append(np.abs(visc_rhs(claw, {"type": "hll"}, Q) - ex).max(axis=1) / np.abs(ex).max(axis=1)[:, None].ravel())
        order = np.log2(np.array(errs[0][1:]) / np.array(errs[1][1:]))   # momentum + energy
        self.assertTrue(np.all(order >= 1.8), f"orders {order}, errors {errs}")


class P5Dissipation(unittest.TestCase):
    def test_viscous_operator_damps_checkerboard(self):
        """An odd-even (checkerboard) velocity is invisible to averaged cell gradients; the compact
        normal correction must still damp it: kinetic-energy rate sum rho v . R_visc < 0, and the
        rate matches the compact stencil: d_x varpi_11 + d_y varpi_12 = mu (4/3 v_xx + v_yy) with
        v_xx = v_yy = -4 v / h^2 for the odd-even mode."""
        n, mu = 8, 0.05
        mesh = square(n, n, periodic=True)
        claw = NavierStokes(mesh, gamma=GAMMA, mu=mu, Pr=0.72)
        g = mesh.to_grid(np.arange(mesh.ncells))
        chk = np.zeros(mesh.ncells)
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        chk[g.ravel()] = ((-1.0) ** (ii + jj)).ravel()
        claw.set_state(1.0, np.vstack([0.01 * chk, np.zeros(mesh.ncells)]), 1.0)
        R = visc_rhs(claw, {"type": "hll"}, claw.Q)
        rate = np.sum(claw.Q[1] * R[1])
        self.assertLess(rate, 0.0, "viscous term feeds the odd-even mode")
        h = 1.0 / n
        np.testing.assert_allclose(R[1], mu * (4 / 3 + 1) * (-4 / h ** 2) * 0.01 * chk, rtol=1e-10)


class P5ViscousBoundary(unittest.TestCase):
    def test_scalar_viscous_bcs(self):
        """Eq. (6) with nu > 0 and a nonzero gradient (advection-diffusion and Burgers)."""
        r = rng()
        for claw in (LinearAdvectionDiffusion(square(), beta=np.array([[0.6], [-0.8]]), nu=0.3),
                     Burgers(line(), nu=0.3)):
            d = claw.d
            u = r.uniform(-2, 2, (1, K))
            n = unit_normals(r, d) if d > 1 else np.sign(r.normal(size=(1, K)))
            g = r.normal(size=(1, d, K))
            gn = np.sum(g * n, axis=1)
            exact = nflux(claw, u, n) - 0.3 * gn
            sp = (np.sum(claw.beta * n, axis=0) if d > 1 else u[0] * n[0])[None]
            out = sp >= 0
            for bc in claw.BCS:
                with self.subTest(eq=type(claw).__name__, bc=bc):
                    qb = u
                    fb = claw.f_boundary(u, g, n, bc, qb=qb, gb=gn)
                    np.testing.assert_allclose(claw.q_boundary(u, n, bc, qb=qb), u, atol=1e-12)
                    if bc in ("char", "out"):
                        # outflow part: homogeneous Neumann (no diffusive flux); inflow: full flux
                        want = np.where(out, nflux(claw, u, n), exact) if bc == "char" else nflux(claw, u, n)
                        np.testing.assert_allclose(fb, want, atol=1e-12)
                    else:
                        np.testing.assert_allclose(fb, exact, atol=1e-12)

    def _ns_state(self, r, d, k=K):
        claw = NavierStokes(square() if d == 2 else line(), gamma=GAMMA, mu=0.2, Pr=0.72)
        rho = r.uniform(0.5, 2, k)
        v = r.uniform(-1, 1, (d, k))
        P = r.uniform(0.5, 2, k)
        return claw, rho, v, P

    def _cons_grad(self, claw, rho, v, P, grho, gv, gP):
        """g = d(q)/dx_j by the product rule, for q = [rho, rho v, P/(g-1) + rho |v|^2 / 2]."""
        d = v.shape[0]
        g = np.zeros((d + 2, d) + rho.shape)
        g[0] = grho
        for i in range(d):
            g[1 + i] = v[i] * grho + rho * gv[i]
        g[-1] = gP / (GAMMA - 1) + 0.5 * np.sum(v * v, axis=0) * grho + rho * np.einsum("i...,ij...->j...", v, gv)
        return g

    def test_ns_viscous_bcs(self):
        """Eq. (6) for subin / subout / slipwall / stickwall with mu > 0: build states and gradients
        that satisfy each condition, then f^B = f_invisc n - f_visc n (independent viscous flux)."""
        r = rng()
        for d in (1, 2):
            claw, rho, v, P = self._ns_state(r, d)
            n = unit_normals(r, d) if d == 2 else np.sign(r.normal(size=(1, K)))
            grho = r.normal(size=(d, K))
            gv = r.normal(size=(d, d, K))
            gP = r.normal(size=(d, K))

            def adiabatic(gP_):
                # make grad e . n = 0: grad e = (gP/rho - P grho / rho^2)/(g-1)
                ge = (gP_ / rho - P * grho / rho ** 2)
                return gP_ - rho * np.sum(ge * n, axis=0) * n

            vt = v - np.sum(v * n, axis=0) * n
            cases = (
                ("subin", v, adiabatic(gP), gv),                    # rho, v prescribed; adiabatic
                ("subout", v, gP, np.zeros_like(gv)),               # P prescribed; stress-free
                ("slipwall", vt, adiabatic(gP),                     # v.n = 0, no tangential stress
                 0.7 * np.eye(d)[..., None] * np.ones(K)),
                ("stickwall", v, adiabatic(gP), gv),                # v = v_wall; adiabatic
            )
            for bc, vv, gPP, gvv in cases:
                u = claw.to_conservative(rho, vv, P)
                g = self._cons_grad(claw, rho, vv, P, grho, gvv, gPP)
                ref = ref_ns_visc_flux(rho, vv, P, grho, gvv, gPP, claw.mu, claw.Pr)
                want = nflux(claw, u, n) - np.einsum("mdk,dk->mk", ref, n)
                if bc == "subin":
                    qb = np.vstack([rho, vv])                 # per-face data (d + 1, k)
                elif bc == "subout":
                    qb = P[None]
                elif bc == "stickwall":
                    qb = vv
                else:
                    qb = None
                with self.subTest(d=d, bc=bc):
                    np.testing.assert_allclose(claw.q_boundary(u, n, bc, qb=qb), u, rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(claw.f_boundary(u, g, n, bc, qb=qb), want, rtol=1e-10, atol=1e-10)

    def test_ns_slipwall_no_tangential_stress(self):
        """At a slip wall the viscous momentum flux is (n^T varpi n) n even when the interior
        gradient carries shear: no tangential stress, no heat flux, no mass/energy flux."""
        r = rng()
        claw, rho, v, P = self._ns_state(r, 2)
        n = unit_normals(r, 2)
        v = v - np.sum(v * n, axis=0) * n
        g = self._cons_grad(claw, rho, v, P, r.normal(size=(2, K)), r.normal(size=(2, 2, K)), r.normal(size=(2, K)))
        u = claw.to_conservative(rho, v, P)
        f = claw.f_boundary(u, g, n, "slipwall")
        tang = f[1:3] - np.sum(f[1:3] * n, axis=0) * n
        np.testing.assert_allclose(tang, 0.0, atol=1e-12)
        np.testing.assert_allclose(f[[0, 3]], 0.0, atol=1e-12)
        self.assertGreater(np.abs(np.sum(f[1:3] * n, axis=0) - P).max(), 1e-3)   # normal stress kept

    def test_ns_flux_visc_matches_reference(self):
        r = rng()
        for d in (1, 2):
            claw, rho, v, P = self._ns_state(r, d)
            grho, gv, gP = r.normal(size=(d, K)), r.normal(size=(d, d, K)), r.normal(size=(d, K))
            u = claw.to_conservative(rho, v, P)
            g = self._cons_grad(claw, rho, v, P, grho, gv, gP)
            with self.subTest(d=d):
                np.testing.assert_allclose(claw.flux_visc(u, g), ref_ns_visc_flux(rho, v, P, grho, gv, gP, 0.2, 0.72),
                                           rtol=1e-11, atol=1e-11)

    def _cavity(self, lid, n=6, mu=0.01):
        mesh = square(n, n)
        claw = NavierStokes(mesh, gamma=GAMMA, mu=mu, Pr=0.72)
        claw.set_state(1.0, np.zeros(2), 1 / GAMMA)
        bc = {1: ("stickwall", None), 2: ("stickwall", None), 3: ("stickwall", None), 4: ("stickwall", lid)}
        return mesh, claw, RiemannSolver(claw, "hll", bc)

    def test_moving_stick_wall_shear(self):
        """A moving lid exerts a shear stress on the fluid at rest (g built from q^B), a
        stationary one does not."""
        mesh, claw, s = self._cavity([0.1, 0.0])
        rhs = s.solve_F(claw.Q)
        top = mesh.boundary_labels[3] == 4
        self.assertTrue(np.all(rhs[1, top] > 1e-6), "no shear from the moving wall")
        self.assertLess(np.abs(rhs[1, ~top]).max(), 1e-14)
        mesh, claw, s = self._cavity([0.0, 0.0])
        self.assertLess(np.abs(s.solve_F(claw.Q)).max(), 1e-13)
        # shear stress = mu * v_lid / (h / 2) on the top cells (adiabatic, fluid at rest)
        mesh, claw, s = self._cavity([0.1, 0.0])
        h = 1 / 6
        np.testing.assert_allclose(s.solve_F(claw.Q)[1, top], 0.01 * 0.1 / (h / 2) / h, rtol=1e-12)

    def test_T23_mirror_symmetry(self):
        """Reflecting the cavity (x -> 1 - x, lid velocity reversed) reflects the solution."""
        res = []
        for lid in (0.1, -0.1):
            mesh, claw, s = self._cavity([lid, 0.0], n=6, mu=0.02)
            st = TimeStepper(claw, s, "rk4", 0.4)
            for _ in range(8):
                st.advance_time_step(0.02)
            res.append(mesh.to_grid(claw.Q))
        a, b = res
        mirrored = b[:, ::-1, :].copy()
        mirrored[1] *= -1
        np.testing.assert_allclose(a, mirrored, rtol=1e-12, atol=1e-14)
        self.assertGreater(np.abs(a[1]).max(), 1e-4)


class P5Regression(unittest.TestCase):
    STORED_T6 = 3.976376e-3

    def test_T6_steady(self):
        """T6 (nu = 1) on 10 cells, marched to steady state, against the exact solution."""
        nu, n = 1.0, 10
        mesh = line(n)
        claw = LinearAdvectionDiffusion(mesh, beta=[1.0], nu=nu)
        claw.set_initial_condition(lambda x: x)
        st = TimeStepper(claw, RiemannSolver(claw, bc={1: ("dbc", 0.0), 2: ("dbc", 1.0)}), "rk1", 0.4)
        march(st, 2.5)
        x = mesh.cell_centers[0]
        ex = np.expm1(x / nu) / np.expm1(1 / nu)
        err = np.abs(claw.Q[0] - ex).max()
        self.assertLess(err, 5e-3)
        self.assertLess(abs(err - self.STORED_T6), 0.01 * self.STORED_T6, f"T6 error {err:.6e}")
        # steady: the residual is at round-off level
        self.assertLess(np.abs(st.riemann_solver.solve_F(claw.Q)).max(), 1e-8)


# ====================================================================
# EXTRA stress tests
# ====================================================================
class XFormulas(unittest.TestCase):
    """Fluxes and sources against hand-written formulas (independent of CLAW.py, so a wrong
    flux cannot hide behind consistency tests that compare the code with itself)."""

    def test_fluxes(self):
        r = rng()
        s = equation_sets()
        u = r.uniform(-2, 2, (1, K))
        np.testing.assert_allclose(s["Burgers"].flux_invisc(u)[0, 0], 0.5 * u[0] ** 2)
        np.testing.assert_allclose(s["advection 2D"].flux_invisc(u)[0], np.array([[0.6], [-0.8]]) * u[0])
        sw = s["SWE 2D"]
        q = states(sw, r)
        rho, v = q[0], q[1:] / q[0]
        F = sw.flux_invisc(q)
        np.testing.assert_allclose(F[0], rho * v)
        np.testing.assert_allclose(F[1, 0], rho * v[0] ** 2 + rho ** 2 / 2)
        np.testing.assert_allclose(F[1, 1], rho * v[0] * v[1])
        np.testing.assert_allclose(F[2, 1], rho * v[1] ** 2 + rho ** 2 / 2)
        eu = s["Euler 2D"]
        rho, vel, P = r.uniform(0.2, 3, K), r.uniform(-2, 2, (2, K)), r.uniform(0.2, 3, K)
        q = eu.to_conservative(rho, vel, P)
        np.testing.assert_allclose(q[3], P / 0.4 + 0.5 * rho * (vel ** 2).sum(0))
        F = eu.flux_invisc(q)
        H = (q[3] + P) / rho
        np.testing.assert_allclose(F[0], rho * vel)
        np.testing.assert_allclose(F[1, 0], rho * vel[0] ** 2 + P)
        np.testing.assert_allclose(F[2, 0], rho * vel[0] * vel[1])
        np.testing.assert_allclose(F[3], rho * H * vel)
        lo, hi = eu.wave_speeds(q, np.array([[1.0], [0.0]]) * np.ones(K))
        np.testing.assert_allclose(hi, vel[0] + np.sqrt(1.4 * P / rho))

    def test_sources(self):
        mesh = line(8)
        sw = ShallowWater(mesh, grad_h=lambda x: 0.3 + x, grav=9.81)
        Q = np.vstack([np.linspace(1, 2, 8), np.zeros(8)])
        np.testing.assert_allclose(sw.source(Q)[1], 9.81 * Q[0] * (0.3 + mesh.cell_centers[0]))
        np.testing.assert_array_equal(sw.source(Q)[0], 0)
        qd = QuasiOneDEuler(mesh, area=lambda x: 1 + x ** 2, dAdx=lambda x: 2 * x)
        x = mesh.cell_centers[0]
        A = 1 + x ** 2
        Q = A * qd.to_conservative(np.full(8, 1.2), np.full((1, 8), 0.4), np.full(8, 0.9))
        np.testing.assert_allclose(qd.source(Q), np.vstack([0 * x, 0.9 * 2 * x, 0 * x]), atol=1e-13)

    def test_quasi1d_rest_is_steady(self):
        """Gas at rest in a constant-area duct with pressure BCs is an exact steady state."""
        mesh = line(16)
        qd = QuasiOneDEuler(mesh, area=lambda x: 2 + 0 * x, dAdx=lambda x: 0 * x)
        qd.set_initial_condition(qd.A * qd.to_conservative(np.ones(16), np.zeros((1, 16)), np.ones(16)))
        rhs = RiemannSolver(qd, "hll", {1: ("subin", (1.0, [0.0], 1.0)), 2: ("subout", (1.0, [0.0], 1.0))}).solve_F(qd.Q)
        self.assertLess(np.abs(rhs).max(), 1e-13)

    def test_quasi1d_varying_area_converges(self):
        """Gas at rest in a varying nozzle: the momentum residual -> 0 at second order (the
        P dA/dx source balances the pressure flux; the scheme is not exactly well balanced)."""
        res = []
        for n in (20, 40):
            mesh = line(n)
            qd = QuasiOneDEuler(mesh, area=lambda x: 1 + 0.5 * x ** 2 + 0.4 * x ** 3,
                                dAdx=lambda x: x + 1.2 * x ** 2)
            qd.set_initial_condition(qd.A * qd.to_conservative(np.ones(n), np.zeros((1, n)), np.ones(n)))
            rhs = RiemannSolver(qd, "hll", {1: ("subin", (1.0, [0.0], 1.0)), 2: ("subout", (1.0, [0.0], 1.0))}).solve_F(qd.Q)
            res.append(np.abs(rhs[1, 2:-2]).max())
        self.assertGreater(np.log2(res[0] / res[1]), 1.8, res)


class XInvariance(unittest.TestCase):
    def test_rotational_invariance(self):
        """F*(R ql, R qr, R n) = R F*(ql, qr, n) for SWE and Euler (2D), both fluxes."""
        r = rng()
        th = r.uniform(0, 2 * np.pi, K)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        rot = lambda vec: np.einsum("ijk,jk->ik", R, vec)
        for name in ("SWE 2D", "Euler 2D"):
            claw = equation_sets()[name]
            a, b, n = states(claw, r), states(claw, r), unit_normals(r, 2)
            ra, rb = a.copy(), b.copy()
            ra[1:3], rb[1:3] = rot(a[1:3]), rot(b[1:3])
            for flux in ("rusanov", "hll"):
                F = RiemannSolver(claw, flux)._numerical_flux
                f, fr = F(a, b, n), F(ra, rb, rot(n))
                with self.subTest(eq=name, flux=flux):
                    np.testing.assert_allclose(fr[1:3], rot(f[1:3]), rtol=1e-11, atol=1e-11)
                    np.testing.assert_allclose(fr[0], f[0], rtol=1e-11, atol=1e-11)

    def test_galilean_uniform_states(self):
        """Uniform states are steady on periodic meshes for every law and order."""
        r = rng()
        for name, claw in equation_sets().items():
            mesh = square(5, 4, periodic=True) if claw.d == 2 else line(9, periodic=True)
            c = type(claw)(mesh) if name in ("Burgers", "Euler 1D", "Euler 2D") else None
            if c is None:
                continue
            q = states(c, r, 1)
            c.set_initial_condition(np.repeat(q, mesh.ncells, axis=1))
            for p in (1, 2):
                with self.subTest(eq=name, p=p):
                    self.assertLess(np.abs(RiemannSolver(c, "hll", p=p).solve_F(c.Q)).max(), 1e-12)

    def test_scaling_extreme_magnitudes(self):
        """Euler flux consistency at density scales 1e-6 and 1e6 (relative accuracy holds)."""
        r = rng()
        claw = equation_sets()["Euler 2D"]
        for scale in (1e-6, 1e6):
            u = states(claw, r) * scale
            n = unit_normals(r, 2)
            with self.subTest(scale=scale):
                np.testing.assert_allclose(RiemannSolver(claw, "hll")._numerical_flux(u, u, n),
                                           nflux(claw, u, n), rtol=1e-11, atol=1e-11 * scale)


class XStress(unittest.TestCase):
    def test_123_problem_positivity(self):
        """Toro's 123 problem (two strong rarefactions, near vacuum): density and pressure stay
        positive with HLL and Rusanov."""
        for flux in ("hll", "rusanov"):
            mesh = line(80)
            claw = Euler(mesh)
            x = mesh.cell_centers[0]
            claw.set_state(1.0, np.where(x < 0.5, -2.0, 2.0)[None], 0.4)
            st = TimeStepper(claw, RiemannSolver(claw, flux), "rk1", 0.4)
            march(st, 0.15)
            rho, _, _, P = claw._prim(claw.Q)
            with self.subTest(flux=flux):
                self.assertTrue(np.all(rho > 0) and np.all(P > 0), f"min rho {rho.min()}, min P {P.min()}")
                self.assertLess(rho[len(x) // 2], 0.2)                 # it is near vacuum in the middle

    def test_burgers_no_expansion_shock(self):
        """Burgers with -1 | +1 must open a rarefaction (entropy solution), not stay as a shock."""
        for flux in ("rusanov", "hll"):
            mesh = line(80, -1, 1)
            claw = Burgers(mesh)
            claw.set_initial_condition(lambda x: np.where(x < 0, -1.0, 1.0))
            march(TimeStepper(claw, RiemannSolver(claw, flux), "rk3", 0.4), 0.5)
            x = mesh.cell_centers[0]
            fan = np.abs(x) < 0.3
            with self.subTest(flux=flux):
                np.testing.assert_allclose(claw.Q[0, fan], x[fan] / 0.5, atol=0.15)
                self.assertTrue(np.all(np.diff(claw.Q[0]) >= -1e-12), "not monotone")

    def test_shock_speed_rankine_hugoniot(self):
        """Burgers 2 | 0 shock moves at speed 1 (conservation form gives the right speed)."""
        mesh = line(100, 0, 1)
        claw = Burgers(mesh)
        claw.set_initial_condition(lambda x: np.where(x < 0.2, 2.0, 0.0))
        march(TimeStepper(claw, RiemannSolver(claw, "rusanov", {1: ("dbc", 2.0)}), "rk3", 0.4), 0.4)
        mass = claw.Q[0] @ mesh.cell_volumes
        self.assertAlmostEqual(mass, 2.0 * 0.6, delta=2e-3)        # shock at 0.2 + 1 * 0.4

    def test_swe_dam_break_positive(self):
        mesh = line(60, 0, 1)
        sw = ShallowWater(mesh, grav=1.0)
        x = mesh.cell_centers[0]
        sw.set_initial_condition(np.vstack([np.where(x < 0.5, 1.0, 1e-3), 0 * x]))
        march(TimeStepper(sw, RiemannSolver(sw, "hll", {1: ("wall", None), 2: ("wall", None)}), "rk1", 0.3), 0.2)
        self.assertTrue(np.all(sw.Q[0] > 0) and np.all(np.isfinite(sw.Q)))
        self.assertAlmostEqual(sw.Q[0] @ mesh.cell_volumes, 0.5 + 0.5e-3, places=12)   # walls: mass kept

    def test_run_lands_on_output_times(self):
        mesh = line(20, periodic=True)
        claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
        claw.set_initial_condition(lambda x: np.sin(2 * np.pi * x))
        st = TimeStepper(claw, RiemannSolver(claw), "rk3", 0.9)
        with tempfile.TemporaryDirectory() as tmp:
            T = st.run(T_end=0.5, output_dir=Path(tmp), output_times=[0.123, 0.3, 0.7])
            data = np.load(Path(tmp) / "solution.npz")
            np.testing.assert_array_equal(data["t"], [0.0, 0.123, 0.3, 0.5])
            self.assertEqual(T, 0.5)
            np.testing.assert_array_equal(data["Q"][-1], claw.Q)

    def test_input_validation(self):
        mesh = line(5)
        claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
        with self.assertRaises(ValueError):
            RiemannSolver(claw, "nope")
        with self.assertRaises(ValueError):
            RiemannSolver(claw, p=3)
        with self.assertRaises(ValueError):
            TimeStepper(claw, RiemannSolver(claw), "rk7")
        with self.assertRaises(ValueError):
            claw.q_boundary(np.ones((1, 2)), np.ones((1, 2)), "wall")
        with self.assertRaises(ValueError):
            claw.set_initial_condition(np.ones(4))
        with self.assertRaises(ValueError):
            Burgers(square())
        with self.assertRaises(NotImplementedError):
            RiemannSolver(claw, "roe").solve_F(np.ones((1, 5)))
        with self.assertRaises(ValueError):
            build_1d_cartesian_mesh(np.array([0.0, 0.5, 0.4]))


# ====================================================================
# FAST SOLVER (numba) against the NumPy solver
# ====================================================================
def fast():
    import fast_solver
    return fast_solver


def rand_q(claw, r):
    Q = states(claw, r, claw.ncells)
    if claw.n_vars > 1:
        Q = 0.7 * Q.mean(axis=1, keepdims=True) + 0.3 * Q
    return Q


def assert_rhs_equal(tc, claw, Q, rtol=1e-12, mask=None, **kw):
    fs = fast()
    # the numba path calls the unlimited second-order slopes "centered"; the NumPy solver "unlim_MUSCL"
    kw_np = dict(kw, slope_method="unlim_MUSCL") if kw.get("slope_method") == "centered" else kw
    a = RiemannSolver(claw, **kw_np).solve_F(Q)
    s = fs.FastRiemannSolver(claw, **kw)
    tc.assertTrue(s._fast, f"fast path not taken for {kw}")
    b = s.solve_F(Q)
    if mask is not None:
        a, b = a[:, mask], b[:, mask]
    scale = max(np.abs(a).max(), 1.0)
    np.testing.assert_allclose(b, a, rtol=0, atol=rtol * scale)


class FastKernels(unittest.TestCase):
    def test_every_compiled_kernel_periodic(self):
        """All (law, flux, viscous, order) kernels: rhs equals NumPy on periodic 1D and 2D meshes,
        stretched, with a spatially varying nu."""
        r = rng()
        m1 = build_1d_cartesian_mesh(stretched(23, 1.04), periodic=True)
        m2 = build_cartesian_mesh([stretched(7, 1.1), stretched(6, 0.92)], periodic=True)
        seen = set()
        for mesh in (m1, m2):
            for kind in ("lin", "burg", "swe"):
                if kind == "burg" and mesh.dim == 2:
                    continue
                for visc in (False, True):
                    if kind == "lin":
                        # constant beta (varying beta: see test_varying_beta_*); varying nu
                        nu = ((lambda x: 0.01 + 0.02 * x) if mesh.dim == 1 else
                              (lambda x, y: 0.01 + 0.02 * x * y)) if visc else 0.0
                        claw = LinearAdvectionDiffusion(mesh, beta=np.array([[0.8], [-0.6]])[:mesh.dim], nu=nu)
                    elif kind == "burg":
                        claw = Burgers(mesh, nu=0.02 if visc else 0.0)
                    else:
                        claw = ShallowWater(mesh, grav=1.0)
                        claw.nu = 0.015 if visc else 0.0
                    Q = rand_q(claw, r)
                    for flux in ("rusanov", "hll"):
                        for p in (1, 2):
                            with self.subTest(kind=kind, d=mesh.dim, visc=visc, flux=flux, p=p):
                                assert_rhs_equal(self, claw, Q, type=flux, p=p)
                                seen.add((kind, flux, visc, p))
        self.assertEqual(len(seen), 24)

    def test_gas_dynamics(self):
        """Euler, Navier-Stokes and quasi-1D: every flux, p = 1 and 2 (both slopes) on periodic
        meshes, every boundary condition at p = 1 on bounded ones; 1D and 2D."""
        r = rng()
        for periodic in (True, False):
            for mesh in (line(13, periodic=periodic),
                         build_cartesian_mesh([stretched(6, 1.2), stretched(5, 0.9)], periodic=periodic)):
                d, nc = mesh.dim, mesh.ncells
                laws = [Euler(mesh), NavierStokes(mesh, mu=0.05)]
                if d == 1:
                    laws.append(QuasiOneDEuler(mesh, area=lambda x: 1 + 0.5 * (x - 0.4) ** 2,
                                               dAdx=lambda x: x - 0.4))
                for claw in laws:
                    claw.set_state(1 + 0.4 * r.random(nc), 3 * r.random((d, nc)) - 1.5, 1 + 0.5 * r.random(nc))
                    quasi = isinstance(claw, QuasiOneDEuler)
                    far = np.array([1.2] + [0.3] * d + [1.1])
                    data = ({"subin": np.array([1.2, 0.0, 1.1]), "subout": np.array([1.0, 0.0, 0.8])} if quasi
                            else {"supin": far, "supout": None, "slipwall": None, "stickwall": np.full(d, 0.2),
                                  "subin": far[:-1], "subout": np.array([0.8])})
                    names = list(data)
                    if periodic:
                        cases = [(None, 1, "minmod"), (None, 2, "minmod"), (None, 2, "centered")]
                    else:           # each condition visits each side
                        cases = [({lab: (names[(k + lab) % len(names)], data[names[(k + lab) % len(names)]])
                                   for lab in range(1, 2 * d + 1)}, 1, "minmod") for k in range(len(names))]
                    for bc, p, slopes in cases:
                        for flux in ("rusanov", "hll"):
                            with self.subTest(law=type(claw).__name__, d=d, flux=flux, p=p, slopes=slopes,
                                              bc=bc and [v[0] for v in bc.values()]):
                                assert_rhs_equal(self, claw, claw.Q, type=flux, bc=bc, p=p,
                                                 slope_method=slopes)

    def test_centered_slopes(self):
        r = rng()
        mesh = build_cartesian_mesh([stretched(7, 1.1), stretched(6, 0.92)], periodic=True)
        claw = ShallowWater(mesh, grav=1.0)
        assert_rhs_equal(self, claw, rand_q(claw, r), type="hll", p=2, slope_method="centered")

    def test_unlimited_slopes_bounded_meshes(self):
        """slope_method 'unlim_MUSCL' (also accepted as 'centered'): the one-sided three-point
        boundary stencil of the NumPy solver is reproduced by the numba kernel, 1D and 2D,
        stretched, including a 2-cell-wide mesh (two-point fallback)."""
        r = rng()
        for mesh in (build_1d_cartesian_mesh(stretched(12, 1.1)),
                     build_cartesian_mesh([stretched(7, 1.2), stretched(6, 0.9)]),
                     build_cartesian_mesh([stretched(2, 1.0), stretched(5, 0.9)])):
            claw = ShallowWater(mesh, grav=1.0)
            Q = rand_q(claw, r)
            for flux in ("rusanov", "hll"):
                for name in ("unlim_MUSCL", "centered"):
                    with self.subTest(d=mesh.dim, n=mesh.ncells, flux=flux, slope=name):
                        assert_rhs_equal(self, claw, Q, type=flux, p=2, slope_method=name)

    def _varying_beta(self):
        mesh = line(40, periodic=True)
        claw = LinearAdvectionDiffusion(mesh, beta=lambda x: (1 + 0.5 * np.sin(2 * np.pi * x) ** 2)[None])
        claw.set_initial_condition(lambda x: 2 + np.sin(4 * np.pi * x) + 0.5 * np.cos(2 * np.pi * x))
        return mesh, claw

    def test_varying_beta_matches_numpy(self):
        mesh, claw = self._varying_beta()
        assert_rhs_equal(self, claw, claw.Q, type="rusanov")

    def test_varying_beta_conservative(self):
        fs = fast()
        mesh, claw = self._varying_beta()
        V = mesh.cell_volumes
        m0 = claw.Q[0] @ V
        march(fs.FastTimeStepper(claw, fs.FastRiemannSolver(claw), "rk4", 0.4), 1.0)
        self.assertLess(abs(claw.Q[0] @ V - m0), 1e-12)

    def test_every_boundary_code(self):
        """Every boundary condition of every supported law (and an unlisted label = outflow), p = 1,
        1D and 2D, nonzero viscosity where the law has one."""
        r = rng()
        m1, m2 = line(17), build_cartesian_mesh([stretched(6, 1.2), stretched(5, 0.9)])
        for mesh in (m1, m2):
            d = mesh.dim
            labels = list(range(1, 2 * d + 1))
            lin = LinearAdvectionDiffusion(mesh, beta=np.array([[0.7], [-0.4]])[:d], nu=0.03)
            burg = Burgers(mesh, nu=0.02) if d == 1 else None
            swe = ShallowWater(mesh, grav=2.0)
            far = np.array([1.5, 0.2, -0.1][:d + 1])
            sets = [(lin, ["char", "dbc", "nbc"], lambda: r.uniform(-1, 1)),
                    (swe, ["in", "out", "wall", "flather"], lambda: far)]
            if burg is not None:
                sets.append((burg, ["char", "dbc", "out"], lambda: r.uniform(-1, 1)))
            for claw, names, data in sets:
                Q = rand_q(claw, r)
                if isinstance(claw, Burgers):
                    Q[0, 0], Q[0, -1] = -0.8, 0.9       # outflow at both ends somewhere
                for name in names:
                    for flux in ("rusanov", "hll"):
                        bc = {lab: (name, data()) for lab in labels[:-1]}   # last label left unlisted
                        with self.subTest(law=type(claw).__name__, d=d, bc=name, flux=flux):
                            assert_rhs_equal(self, claw, Q, type=flux, bc=bc)
                # all different conditions at once
                bc = {lab: (names[i % len(names)], data()) for i, lab in enumerate(labels)}
                with self.subTest(law=type(claw).__name__, d=d, bc="mixed"):
                    assert_rhs_equal(self, claw, Q, type="hll", bc=bc)

    def test_boundary_data_varying_per_cell(self):
        """Far-field data given per cell (m, ncells), e.g. a tide."""
        r = rng()
        mesh = square(6, 5)
        swe = ShallowWater(mesh, grav=9.81)
        Q = rand_q(swe, r)
        qb = np.vstack([r.uniform(1, 2, mesh.ncells), r.uniform(-0.2, 0.2, (2, mesh.ncells))])
        for name in ("flather", "in"):
            with self.subTest(bc=name):
                assert_rhs_equal(self, swe, Q, type="hll", bc={1: (name, qb), 2: ("wall", None), 3: (name, qb)})

    def test_second_order_nonperiodic_interior(self):
        """p = 2 on a bounded mesh: equal to NumPy away from the boundary. (Next to the boundary the
        two differ by design: fast uses a zero slope, NumPy wraps around, see the P3 known issue.)"""
        r = rng()
        mesh = square(9, 8)
        claw = ShallowWater(mesh, grav=1.0)
        Q = rand_q(claw, r)
        g = mesh.to_grid(np.arange(mesh.ncells))
        mask = np.zeros(mesh.ncells, bool)
        mask[g[2:-2, 2:-2].ravel()] = True
        assert_rhs_equal(self, claw, Q, mask=mask, type="hll", p=2, bc={k: ("wall", None) for k in (1, 2, 3, 4)})

    def test_unstructured_meshes(self):
        """Simplex meshes (pentagon, ND logo, NACA) at first order: rhs equals NumPy."""
        r = rng()
        for name in ("regpoly0cfg2-simp-nref2p1.mat", "nd0-simp-nref0p1.mat", "nacasym0cfg0-simp-nref0p1.mat"):
            mesh = provided(name)
            labels = sorted(set(mesh.boundary_labels[mesh.boundary_labels > 0].tolist()))
            lin = LinearAdvectionDiffusion(mesh, beta=np.array([[0.6], [0.8]]), nu=0.01)
            swe = ShallowWater(mesh, grav=9.81)
            for claw, bc in ((lin, {labels[0]: ("char", 0.5), labels[1]: ("dbc", -0.2)}),
                             (swe, {labels[0]: ("wall", None), labels[1]: ("flather", [2.0, 0.1, 0.0])})):
                Q = rand_q(claw, r)
                for flux in ("rusanov", "hll"):
                    with self.subTest(mesh=name, law=type(claw).__name__, flux=flux):
                        assert_rhs_equal(self, claw, Q, type=flux, bc=bc)

    def test_source_offset_and_reference(self):
        """Bed source term, rhs_offset and recon_ref."""
        fs = fast()
        r = rng()
        mesh = square(7, 6, periodic=True)
        swe = ShallowWater(mesh, grad_h=lambda x, y: np.array([np.sin(2 * np.pi * x), 0.3 + 0 * y]), grav=9.81)
        Q = rand_q(swe, r)
        for p in (1, 2):
            with self.subTest(p=p):
                assert_rhs_equal(self, swe, Q, type="hll", p=p)
        off = r.normal(size=Q.shape)
        a, b = RiemannSolver(swe, "hll"), fs.FastRiemannSolver(swe, "hll")
        b.rhs_offset = off
        np.testing.assert_allclose(b.solve_F(Q), a.solve_F(Q) - off, atol=1e-12)
        # reconstructing Q - Q is first order
        c, d = fs.FastRiemannSolver(swe, "hll", p=2), fs.FastRiemannSolver(swe, "hll", p=1)
        c.recon_ref = Q.copy()
        np.testing.assert_allclose(c.solve_F(Q), d.solve_F(Q), atol=1e-12)
        # reconstructing about a linear reference keeps p = 2 exact on that reference
        c.recon_ref = Q * 0.5
        self.assertGreater(np.abs(c.solve_F(Q) - d.solve_F(Q)).max(), 1e-6)

    def test_lake_at_rest_with_reference(self):
        """Lake at rest over a bump: with recon_ref = rest state and rhs_offset = rhs(rest), the
        rest state is reproduced exactly (the tsunami model's well-balancing trick)."""
        fs = fast()
        mesh = line(50, 0, 2)
        x = mesh.cell_centers[0]
        h = 1 - 0.2 * np.exp(-50 * (x - 1) ** 2)
        swe = ShallowWater(mesh, grav=9.81)
        swe.set_state(0.0, h, 0.0, grad_h=np.gradient(h, x)[None])
        s = fs.FastRiemannSolver(swe, "hll", {1: ("wall", None), 2: ("wall", None)}, p=2)
        s.recon_ref = swe.Q.copy()
        s.rhs_offset = s.solve_F(swe.Q)
        np.testing.assert_array_equal(s.solve_F(swe.Q), 0.0)


class FastSteppers(unittest.TestCase):
    def _pair(self, kind="swe", n=24):
        r = rng()
        mesh = build_cartesian_mesh([stretched(n, 1.03), stretched(9, 1.0)], periodic=True)
        if kind == "swe":
            make = lambda: ShallowWater(mesh, grav=1.0)
        else:
            make = lambda: LinearAdvectionDiffusion(mesh, beta=np.array([[1.0], [0.5]]), nu=0.002)
        a, b = make(), make()
        Q = rand_q(a, r)
        a.set_initial_condition(Q)
        b.set_initial_condition(Q.copy())
        return a, b

    def test_rk_steps_match(self):
        fs = fast()
        for scheme in ("rk1", "rk3", "rk4"):
            for p in (1, 2):
                a, b = self._pair()
                ta = TimeStepper(a, RiemannSolver(a, "hll", p=p), scheme, 0.4)
                tb = fs.FastTimeStepper(b, fs.FastRiemannSolver(b, "hll", p=p), scheme, 0.4)
                dt = ta.compute_minimum_dt()
                for _ in range(10):
                    ta.advance_time_step(dt)
                    tb.advance_time_step(dt)
                with self.subTest(scheme=scheme, p=p):
                    np.testing.assert_allclose(b.Q, a.Q, rtol=1e-12, atol=1e-12)

    def test_full_run_matches(self):
        """TimeStepper.run with the fast classes = NumPy classes (same dt), including snapshots."""
        fs = fast()
        a, b = self._pair("lin")
        ta = TimeStepper(a, RiemannSolver(a, "rusanov", p=2), "rk3", 0.4)
        tb = fs.FastTimeStepper(b, fs.FastRiemannSolver(b, "rusanov", p=2), "rk3", 0.4)
        dt = ta.compute_minimum_dt()
        ta.compute_minimum_dt = tb.compute_minimum_dt = lambda: dt
        with tempfile.TemporaryDirectory() as tmp:
            ta.run(0.3, output_dir=Path(tmp) / "a", output_times=[0.1, 0.2])
            tb.run(0.3, output_dir=Path(tmp) / "b", output_times=[0.1, 0.2])
            A, B = np.load(Path(tmp) / "a" / "solution.npz"), np.load(Path(tmp) / "b" / "solution.npz")
            np.testing.assert_array_equal(A["t"], B["t"])
            np.testing.assert_allclose(B["Q"], A["Q"], rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(B["F"], A["F"], rtol=1e-11, atol=1e-11)

    def test_deterministic_and_chunk_independent(self):
        fs = fast()
        a, _ = self._pair()
        s = fs.FastRiemannSolver(a, "hll", p=2)
        ref = s.solve_F(a.Q)
        np.testing.assert_array_equal(s.solve_F(a.Q), ref)
        for nchunk in (1, 3, 7, 1000):
            s._fast_args["nchunk"] = nchunk
            with self.subTest(nchunk=nchunk):
                np.testing.assert_array_equal(s.solve_F(a.Q), ref)

    def test_fallbacks(self):
        """Unsupported laws / fluxes / slopes use the NumPy path and give identical results."""
        fs = fast()
        r = rng()
        mesh = line(12, periodic=True)
        eu = Euler(mesh)
        eu.set_initial_condition(rand_q(eu, r))
        lin = LinearAdvectionDiffusion(mesh, beta=[1.0])
        lin.set_initial_condition(rand_q(lin, r))

        class Sourced(Euler):                       # a modified law must not take the compiled path
            def source(self, u, g=None):
                return 0.1 * np.asarray(u, dtype=float)

        src = Sourced(mesh)
        src.set_initial_condition(eu.Q.copy())
        for claw, kw in ((src, {"type": "hll"}),):
            s = fs.FastRiemannSolver(claw, **kw)
            with self.subTest(law=type(claw).__name__, **kw):
                self.assertFalse(s._fast)
                np.testing.assert_array_equal(s.solve_F(claw.Q), RiemannSolver(claw, **kw).solve_F(claw.Q))
                self.assertEqual(fs.FastTimeStepper(claw, s).compute_minimum_dt(),
                                 TimeStepper(claw, s).compute_minimum_dt())
            s.rhs_offset = np.full_like(claw.Q, 0.25)                 # offset on the NumPy path too
            np.testing.assert_allclose(s.solve_F(claw.Q), RiemannSolver(claw, **kw).solve_F(claw.Q) - 0.25,
                                       atol=1e-14)
        with self.assertRaises(ValueError):
            fs.FastRiemannSolver(lin, bc={1: ("wall", None)})

    def test_dt_1d_matches(self):
        """1D inviscid: the fast time step equals eq. (73)."""
        fs = fast()
        r = rng()
        mesh = build_1d_cartesian_mesh(stretched(30, 1.05))
        for claw in (Burgers(mesh), ShallowWater(mesh, grav=1.0)):
            claw.set_initial_condition(rand_q(claw, r))
            s = fs.FastRiemannSolver(claw, "hll")
            with self.subTest(law=type(claw).__name__):
                self.assertAlmostEqual(fs.FastTimeStepper(claw, s, cfl=0.4).compute_minimum_dt(),
                                       TimeStepper(claw, s, cfl=0.4).compute_minimum_dt(), places=14)

    def test_dt_eq73_2d_and_gas(self):
        """Eq. (73) in 2D with viscosity and for the gas dynamics equations."""
        fs = fast()
        r = rng()
        mesh = square(8, 7, periodic=True)
        swe = ShallowWater(mesh, grav=1.0)
        swe.nu = 0.02
        eu = Euler(mesh)
        eu.set_state(1 + r.random(mesh.ncells), r.random((2, mesh.ncells)), 1 + r.random(mesh.ncells))
        swe.set_initial_condition(rand_q(swe, r))
        for claw in (swe, eu):
            s = fs.FastRiemannSolver(claw, "hll")
            with self.subTest(law=type(claw).__name__):
                np.testing.assert_allclose(fs.FastTimeStepper(claw, s).compute_minimum_dt(),
                                           TimeStepper(claw, s).compute_minimum_dt(), rtol=1e-13)

    def test_array_dt(self):
        """Local time stepping: a time step per cell."""
        fs = fast()
        for scheme in ("rk1", "rk3", "rk4"):
            a, b = self._pair()
            ta = TimeStepper(a, RiemannSolver(a, "hll"), scheme)
            tb = fs.FastTimeStepper(b, fs.FastRiemannSolver(b, "hll"), scheme)
            dt = ta.compute_minimum_dt() * rng().uniform(0.3, 1.0, a.ncells)
            for _ in range(3):
                ta.advance_time_step(dt)
                tb.advance_time_step(dt)
            with self.subTest(scheme=scheme):
                np.testing.assert_allclose(b.Q, a.Q, rtol=1e-12, atol=1e-12)

    def test_dt_never_exceeds_eq73(self):
        fs = fast()
        mesh = square(10, 10, periodic=True)
        claw = LinearAdvectionDiffusion(mesh, beta=np.array([[1.0], [1.0]]) / np.sqrt(2), nu=0.01)
        claw.set_initial_condition(np.zeros((1, 100)))
        s = fs.FastRiemannSolver(claw)
        self.assertLessEqual(fs.FastTimeStepper(claw, s, cfl=0.4).compute_minimum_dt(),
                             TimeStepper(claw, s, cfl=0.4).compute_minimum_dt() * (1 + 1e-12))


# ====================================================================
# runner
# ====================================================================
ALL_CLASSES = [P2Flux, P2Jacobian, P2Boundary, P2TimeIntegrator, P2Conservation, P2TimeStep, P2Regression,
               P3Reconstruction, P3TVD, P3Regression,
               P4MeshSanity, P4Unstructured, P4Regression,
               P5Gradients, P5ViscousMMS, P5Dissipation, P5ViscousBoundary, P5Regression,
               XFormulas, XInvariance, XStress,
               FastKernels, FastSteppers]


def load_suite(pattern=None, ids=None):
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in ALL_CLASSES:
        for name in loader.getTestCaseNames(cls):
            tid = f"{cls.__name__}.{name}"
            if pattern and pattern.lower() not in tid.lower():
                continue
            if ids is not None and tid not in ids and cls.__name__ not in ids:
                continue
            suite.addTest(cls(name))
    return suite


class _Result(unittest.TextTestResult):
    def startTest(self, test):
        self._t0 = time.perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        self.times = getattr(self, "times", {})
        self.times[test.id().split(".", 1)[1]] = time.perf_counter() - self._t0
        super().stopTest(test)


def warm_numba():
    """Load (or compile, on a cold cache) the numba kernels once so the tests time the solver."""
    t0 = time.perf_counter()
    fs = fast()
    mesh = line(4, periodic=True)
    claw = LinearAdvectionDiffusion(mesh, beta=[1.0])
    claw.set_initial_condition(np.ones((1, 4)))
    s = fs.FastRiemannSolver(claw)
    fs.FastTimeStepper(claw, s).advance_time_step(0.01)
    return time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", dest="pattern", help="only tests whose id contains this text")
    ap.add_argument("-v", action="store_true", help="one line per test")
    ap.add_argument("--no-mutants", action="store_true", help="skip the bug-injection check")
    ap.add_argument("--mutants-only", action="store_true")
    ap.add_argument("--budget", type=float, default=5.0, help="time budget in seconds (warm cache)")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    t_jit = warm_numba()
    ok = True
    if not args.mutants_only:
        suite = load_suite(args.pattern)
        runner = unittest.TextTestRunner(verbosity=2 if args.v else 1, resultclass=_Result, stream=sys.stdout)
        res = runner.run(suite)
        ok = res.wasSuccessful()
        known = [(t.id().split(".", 1)[1], why[len(KNOWN_PREFIX):]) for t, why in res.skipped
                 if why.startswith(KNOWN_PREFIX)]
        if known:
            print(f"\nKNOWN-ISSUE ({len(known)}): real defects these tests expose (reported, not failed):")
            for tid, why in known:
                print(f"  - {tid}: {why}")
        slow = sorted(res.times.items(), key=lambda kv: -kv[1])[:5]
        print("slowest: " + ", ".join(f"{k} {v:.2f}s" for k, v in slow))
    if not args.no_mutants and not args.pattern:
        import mutation_tests
        ok = mutation_tests.run(sys.modules[__name__], verbose=args.v) and ok
    total = time.perf_counter() - t_start
    print(f"\nnumba kernel load/compile: {t_jit:.2f}s; total wall time: {total:.2f}s "
          f"(excluding the numba load: {total - t_jit:.2f}s, budget {args.budget:.1f}s)")
    if total - t_jit > args.budget:
        print("OVER BUDGET")
        ok = False
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.modules.setdefault("run_tests", sys.modules[__name__])
    sys.exit(main())
