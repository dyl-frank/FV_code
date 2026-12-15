"""Part 4 unit and regression tests (Section 5.4 item 6).

    python tests/Part4_tests/test_part4.py

Deterministic (fixed seeds), runs in about a minute. FV_SRC selects another source tree (used
to demonstrate that the tests catch an injected bug, see inject_bug.py).

Unit tests
    mesh sanity, every provided cfdedu mesh: positive cell areas, outward face normals,
        closed cells (sum of face normal x face length = 0), cell areas summing to the domain
        area (computed independently from the boundary faces), symmetric face connectivity,
        a label on every boundary face; the same for the meshes built by our own generators
    simplex length scale: cell_widths of a triangle = its inscribed-circle radius (Heron)
    unstructured = Cartesian: (1D) line "simp" cells vs the Cartesian line, (2D) a Cartesian
        mesh rebuilt through the generic unstructured path (faces matched by their nodes, no
        grid information) vs build_uniform_cartesian_mesh: right-hand sides and time steps agree
        to round-off
    free-stream preservation: a uniform Euler state has zero residual in every cell without a
        boundary face, on every provided mesh
    conservation: T21 (closed slip-wall pentagon) conserves total mass and energy to round-off
Regression tests
    T4 on the coarsest unstructured (jittered triangle) mesh: L1 error at t = T vs stored value
    T21 on the coarsest provided mesh: kinetic energy at t = T vs stored value
"""
import os
import sys
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = os.environ.get("FV_SRC", str(ROOT / "src"))
sys.path.insert(0, SRC)
from CLAW import Burgers, Euler, LinearAdvectionDiffusion
from mesh import (Mesh, build_1d_cartesian_mesh, build_jittered_line_mesh,
                  build_triangulated_box_mesh, build_uniform_cartesian_mesh)
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

# the cfdedu reader lives outside src/ and puts the repository's src/ on the path; import it
# after the solver modules so it reuses the (possibly FV_SRC) `mesh` module already loaded
sys.path.insert(0, str(ROOT / "base" / "mesh_generation"))
from convert_cfdedu_mesh import read_cfdedu_simplex_mesh
import mesh as _mesh_module
assert Path(_mesh_module.__file__).resolve().parent == Path(SRC).resolve(), "wrong mesh module"

MESH_DIR = ROOT / "cfdedu_py" / "mesh" / "meshes"
PROVIDED = sorted(MESH_DIR.glob("*-simp-*.mat"))
RNG_SEED = 1234

# stored regression values (first order, see the tests below); relative tolerance REG_RTOL
T4_COARSE_L1 = 1.090925e-01
T21_COARSE_KE = 2.164152e-04
REG_RTOL = 1e-4


@lru_cache(maxsize=None)
def provided(path):
    return read_cfdedu_simplex_mesh(path)


def euler_states(claw, rng, k):
    return claw.to_conservative(rng.uniform(0.5, 2.0, k), rng.uniform(-0.5, 0.5, (claw.d, k)),
                                rng.uniform(0.5, 2.0, k))


# ====================================================================
# Mesh sanity
# ====================================================================
def check_mesh(tc, mesh, name):
    nb = mesh.neighbor_cell
    f, c = np.nonzero(nb >= 0)
    # positive areas
    tc.assertTrue(np.all(mesh.cell_volumes > 0), f"{name}: non-positive cell area")
    # outward normals: from the cell centroid towards the face center
    out = np.einsum("dfc,dfc->fc", mesh.face_normals, mesh.face_centers - mesh.cell_centers[:, None])
    tc.assertTrue(np.all(out > 0), f"{name}: inward-pointing face normal")
    # closed cells
    closure = np.abs(np.einsum("dfc,fc->dc", mesh.face_normals, mesh.face_areas)).max()
    tc.assertLess(closure, 1e-12 * mesh.face_areas.max(), f"{name}: cells do not close")
    # face lengths straight from the node coordinates (independent of the mesh's formulas)
    if mesh.dim == 2:
        ends = mesh.node_coords[:, mesh.cell_nodes[mesh.face_nodes]]          # (2, 2, nfaces, ncells)
        length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=0)
    else:
        length = np.ones_like(mesh.face_areas)
    np.testing.assert_allclose(mesh.face_areas, length, rtol=1e-12, err_msg=f"{name}: wrong face length")
    # areas sum to the domain area; domain area from the boundary alone (divergence theorem,
    # exact for straight faces): |Omega| = (1/d) sum_boundary (x_f . N_f) |F|. An inverted
    # (overlapping) cell would be counted with |det J| and break this equality.
    b = nb < 0
    xn = np.einsum("dfc,dfc->fc", mesh.face_centers, mesh.face_normals)
    domain = (xn * length)[b].sum() / mesh.dim
    tc.assertAlmostEqual(mesh.cell_volumes.sum() / domain, 1.0, delta=1e-12,
                         msg=f"{name}: cell areas do not sum to the domain area")
    # connectivity: neighbor of my neighbor is me, normals opposite, same face length
    nf = mesh.neighbor_face
    tc.assertTrue(np.all(nb[nf[f, c], nb[f, c]] == c), f"{name}: asymmetric connectivity")
    np.testing.assert_allclose(mesh.face_normals[:, f, c], -mesh.face_normals[:, nf[f, c], nb[f, c]],
                               atol=1e-12, err_msg=f"{name}: neighbor normals not opposite")
    np.testing.assert_allclose(mesh.face_areas[f, c], mesh.face_areas[nf[f, c], nb[f, c]],
                               rtol=1e-12, err_msg=f"{name}: neighbor face lengths differ")
    # boundary faces are labelled
    tc.assertTrue(np.all(mesh.boundary_labels[b] >= 1), f"{name}: unlabelled boundary face")


class MeshSanityTests(unittest.TestCase):
    def test_provided_meshes(self):
        self.assertGreater(len(PROVIDED), 0, "no provided meshes found")
        for path in PROVIDED:
            with self.subTest(mesh=path.stem):
                check_mesh(self, provided(path), path.stem)

    def test_generated_meshes(self):
        meshes = {"triangles": build_triangulated_box_mesh([0, 0], [2, 1], [9, 5]),
                  "triangles_jitter": build_triangulated_box_mesh([0, 0], [2, 1], [9, 5], jitter=0.25),
                  "line_jitter": build_jittered_line_mesh(0, 1, 12, jitter=0.4)}
        for name, mesh in meshes.items():
            with self.subTest(mesh=name):
                check_mesh(self, mesh, name)

    def test_periodic_triangles(self):
        mesh = build_triangulated_box_mesh([-3, -3], [3, 3], [7, 6], periodic=True, jitter=0.25)
        self.assertFalse(np.any(mesh.neighbor_cell < 0), "periodic mesh has boundary faces")
        self.assertAlmostEqual(mesh.cell_volumes.sum(), 36.0, delta=1e-12)
        closure = np.abs(np.einsum("dfc,fc->dc", mesh.face_normals, mesh.face_areas)).max()
        self.assertLess(closure, 1e-12)

    def test_simplex_length_scale_is_inradius(self):
        mesh = provided(PROVIDED[0])
        xy = mesh.node_coords[:, mesh.cell_nodes]                       # (2, 3, ncells)
        edges = [np.linalg.norm(xy[:, (k + 1) % 3] - xy[:, k], axis=0) for k in range(3)]
        s = sum(edges) / 2
        area = np.sqrt(s * (s - edges[0]) * (s - edges[1]) * (s - edges[2]))    # Heron
        np.testing.assert_allclose(mesh.cell_widths[0], area / s, rtol=1e-10)
        np.testing.assert_allclose(mesh.cell_volumes, area, rtol=1e-10)


# ====================================================================
# Unstructured path = Cartesian (Part 2) path
# ====================================================================
class UnstructuredEqualsCartesianTests(unittest.TestCase):
    def test_line_simplices_equal_cartesian_line(self):
        rng = np.random.default_rng(RNG_SEED)
        for periodic in (True, False):
            simp = build_jittered_line_mesh(0.0, 1.0, 30, periodic=periodic)      # jitter 0
            cart = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, 31), periodic=periodic)
            for make in (lambda m: Euler(m, gamma=1.4), Burgers):
                rhs, dts = [], []
                for mesh in (simp, cart):
                    claw = make(mesh)
                    rng2 = np.random.default_rng(RNG_SEED)
                    claw.Q = (euler_states(claw, rng2, 30) if isinstance(claw, Euler)
                              else rng2.uniform(-1, 1, (1, 30)))
                    bc = {} if periodic else {1: ("slipwall", None), 2: ("slipwall", None)} \
                        if isinstance(claw, Euler) else {}
                    rhs.append(RiemannSolver(claw, type="hll", bc=bc).solve_F(claw.Q))
                    dts.append(TimeStepper(claw, RiemannSolver(claw, bc=bc)).compute_minimum_dt())
                with self.subTest(periodic=periodic, claw=type(claw).__name__):
                    np.testing.assert_allclose(rhs[0], rhs[1], rtol=1e-12, atol=1e-12)
                    self.assertAlmostEqual(dts[0] / dts[1], 1.0, delta=1e-12)

    def test_generic_unstructured_build_equals_cartesian(self):
        cart = build_uniform_cartesian_mesh([0.0, 0.0], [1.0, 0.6], [9, 6])
        generic = Mesh("hcube", cart.node_coords, cart.cell_nodes, cart.boundary_labels)  # faces matched by nodes
        np.testing.assert_array_equal(generic.neighbor_cell, cart.neighbor_cell)
        rng = np.random.default_rng(RNG_SEED)
        rhs = []
        for mesh in (cart, generic):
            claw = Euler(mesh, gamma=1.4)
            claw.Q = euler_states(claw, np.random.default_rng(RNG_SEED), mesh.ncells)
            bc = {1: ("slipwall", None), 2: ("slipwall", None), 3: ("subout", (1.0,)),
                  4: ("subin", (1.0, [0.3, 0.1], 1.0))}
            rhs.append(RiemannSolver(claw, type="hll", bc=bc).solve_F(claw.Q))
        np.testing.assert_allclose(rhs[0], rhs[1], rtol=1e-12, atol=1e-12)

    def test_free_stream_preservation(self):
        for path in PROVIDED:
            mesh = provided(path)
            claw = Euler(mesh, gamma=1.4)
            claw.Q = np.tile(claw.to_conservative(np.array([1.2]), np.array([[0.4], [-0.3]]),
                                                  np.array([0.9])), (1, mesh.ncells))
            rhs = RiemannSolver(claw, type="hll").solve_F(claw.Q)
            interior = np.all(mesh.neighbor_cell >= 0, axis=0)
            with self.subTest(mesh=path.stem):
                self.assertLess(np.abs(rhs[:, interior]).max(), 1e-11)


# ====================================================================
# Conservation and regression
# ====================================================================
def explosion_claw(nref=1):
    mesh = provided(MESH_DIR / f"regpoly0cfg2-simp-nref{nref}p1.mat")
    claw = Euler(mesh, gamma=1.4)
    x1, x2 = mesh.cell_centers
    inside = (x1 - 0.3) ** 2 + (x2 - 0.3) ** 2 <= 0.2 ** 2
    claw.Q = claw.to_conservative(np.where(inside, 1.0, 0.125), np.zeros((2, mesh.ncells)),
                                  np.where(inside, 1.0, 0.1))
    solver = RiemannSolver(claw, type="hll", bc={k: ("slipwall", None) for k in range(1, 6)})
    return claw, solver


class ConservationTests(unittest.TestCase):
    def test_T21_mass_and_energy(self):
        claw, solver = explosion_claw(nref=1)
        V = claw.mesh.cell_volumes
        before = (claw.Q * V).sum(axis=1)
        stepper = TimeStepper(claw, solver, type="rk4", cfl=0.4)
        for _ in range(40):
            stepper.advance_time_step(stepper.compute_minimum_dt())
        after = (claw.Q * V).sum(axis=1)
        self.assertGreater(np.abs(claw.Q[1:3]).max(), 1e-3, "nothing moved")
        np.testing.assert_allclose(after[[0, 3]], before[[0, 3]], rtol=1e-13)


class RegressionTests(unittest.TestCase):
    def test_regression_T4_coarse_unstructured(self):
        beta = np.array([1.0, 1.0]) / np.sqrt(2.0)
        T = 6.0 * np.sqrt(2.0)
        mesh = build_triangulated_box_mesh([-3, -3], [3, 3], [10, 10], periodic=True, jitter=0.2, seed=10)
        claw = LinearAdvectionDiffusion(mesh, beta=beta[:, None])
        g = lambda x1, x2: np.exp(-0.5 * (x1 ** 2 + x2 ** 2))
        claw.set_initial_condition(g)
        with tempfile.TemporaryDirectory() as tmp:
            TimeStepper(claw, RiemannSolver(claw, p=1), type="rk4", cfl=0.4).run(
                T_end=T, output_times=[T], output_dir=Path(tmp))
        # one full period in each direction: the exact solution at T is the initial condition
        err = np.abs(claw.Q[0] - g(*mesh.cell_centers)) @ mesh.cell_volumes / mesh.cell_volumes.sum()
        self.assertAlmostEqual(err / T4_COARSE_L1, 1.0, delta=REG_RTOL, msg=f"L1 = {err:.6e}")

    def test_regression_T21_coarse(self):
        claw, solver = explosion_claw(nref=0)
        with tempfile.TemporaryDirectory() as tmp:
            TimeStepper(claw, solver, type="rk4", cfl=0.4).run(T_end=1.5, output_times=[1.5],
                                                                output_dir=Path(tmp))
        ke = 0.5 * (claw.Q[1] ** 2 + claw.Q[2] ** 2) / claw.Q[0] @ claw.mesh.cell_volumes
        self.assertAlmostEqual(ke / T21_COARSE_KE, 1.0, delta=REG_RTOL, msg=f"KE = {ke:.6e}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
