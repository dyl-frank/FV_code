"""Bug injection (mutation testing): proof that the tests in run_tests.py can fail.

Each mutant is one plausible bug: a flipped sign, a lost factor of one half, a wrong index, a
swapped argument, a skipped step. It is injected into the live code by rewriting the source of a
single function or method (the textual change is shown in the report), the tests named for it
are run, and the change is reverted. A mutant must be "killed": at least one of its tests must
fail. A surviving mutant means a hole in the tests, and fails the run.

    python src/run_tests.py --mutants-only      # this check only
    python src/mutation_tests.py                # same

Mutants of the numba kernels themselves would need a recompile (seconds each), so fast_solver
is mutated at its Python level (boundary-code table, source/slope kernels, stepper stages, time
step, set-up); the kernels' arithmetic is pinned by the fast-vs-NumPy tests.
"""
import importlib
import inspect
import sys
import textwrap
import time
import unittest
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))


@dataclass
class Mutant:
    name: str
    target: str                      # "module:Qualified.name" of the function/method to rewrite
    old: str = ""                    # text replaced (must occur exactly once in that function)
    new: str = ""
    tests: tuple = ()                # test ids ("Class.method" or "Class") expected to catch it
    patch: Callable | None = None    # alternative to old/new: returns an undo function

    def describe(self):
        if self.patch is not None:
            return f"{self.target}: {self.new}"
        return f"{self.target}: {self.old.strip()!r} -> {self.new.strip()!r}"


def _resolve(target):
    modname, qual = target.split(":")
    mod = importlib.import_module(modname)
    owner = mod
    parts = qual.split(".")
    for p in parts[:-1]:
        owner = getattr(owner, p)
    return mod, owner, parts[-1]


def inject(m: Mutant):
    """Apply the mutant; returns the undo function."""
    if m.patch is not None:
        return m.patch()
    mod, owner, name = _resolve(m.target)
    original = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
    src = textwrap.dedent(inspect.getsource(getattr(owner, name)))
    count = src.count(m.old)
    if count != 1:
        raise RuntimeError(f"mutant '{m.name}' is stale: {m.old!r} occurs {count} times in {m.target}")
    src = src.replace(m.old, m.new)
    if isinstance(owner, type):                               # zero-argument super() needs a class cell
        src = src.replace("super()", f"super({owner.__name__}, self)")
    namespace = dict(mod.__dict__)
    exec(compile(src, f"<mutant {m.name}>", "exec"), namespace)
    setattr(owner, name, namespace[name])
    return lambda: setattr(owner, name, original)


def _set_attr(modname, attr, value):
    def patch():
        mod = importlib.import_module(modname)
        old = getattr(mod, attr)
        setattr(mod, attr, value(old) if callable(value) and not isinstance(value, dict) else value)
        return lambda: setattr(mod, attr, old)
    return patch


def _swapped_bc_codes(old):
    new = {k: dict(v) for k, v in old.items()}
    new[0]["dbc"], new[0]["char"] = old[0]["char"], old[0]["dbc"]
    return new


def _zero_slopes(old):
    import numpy as np
    return lambda Q, ref, nb, normals, areas, vols, kind: np.zeros((normals.shape[0],) + Q.shape)


RS = "RiemannSolvers:RiemannSolver"
CL = "CLAW"

MUTANTS = [
    # ---------------------------------------------------------------- numerical fluxes
    Mutant("rusanov anti-dissipation", f"{RS}.solve_F_Rusanov", "- 0.5 * s * (qr - ql)", "+ 0.5 * s * (qr - ql)",
           ("P2Flux.test_upwind_scalar",)),
    Mutant("rusanov half dissipation", f"{RS}.solve_F_Rusanov", "- 0.5 * s * (qr - ql)", "- 0.25 * s * (qr - ql)",
           ("P2Flux.test_upwind_scalar",)),
    Mutant("rusanov one-sided speed", f"{RS}.solve_F_Rusanov",
           "np.maximum(self._wave_speed(ql, n, face), self._wave_speed(qr, n, face))",
           "self._wave_speed(ql, n, face)", ("P2Flux.test_conservation",)),
    Mutant("hll jump sign", f"{RS}.solve_F_HLL", "s1 * s2 * (qr - ql)", "s1 * s2 * (ql - qr)",
           ("P2Flux.test_systems_against_reference_formulas",)),
    Mutant("hll wrong supersonic side", f"{RS}.solve_F_HLL", "np.where(s2 <= 0, fr, star)",
           "np.where(s2 <= 0, fl, star)", ("P2Flux.test_upwind_scalar",)),
    Mutant("hll speeds from left state only", f"{RS}.solve_F_HLL",
           "s1, s2 = np.minimum(lo_l, lo_r), np.maximum(hi_l, hi_r)", "s1, s2 = lo_l, hi_l",
           ("P2Flux.test_conservation",)),
    # ---------------------------------------------------------------- residual assembly
    Mutant("viscous two-point distance missing 1/2", f"{RS}.solve_F",
           "flux = flux - nu * (qr - Q) / (0.5 * (hl + hr))", "flux = flux - nu * (qr - Q) / (hl + hr)",
           ("P5ViscousMMS.test_scalar_viscous_flux_second_order",)),
    Mutant("boundary gradient distance hl instead of hl/2", f"{RS}.solve_F",
           "dq = (q_face - Q) / (0.5 * hl)", "dq = (q_face - Q) / hl",
           ("P5ViscousBoundary.test_moving_stick_wall_shear",)),
    Mutant("NS face-gradient correction sign", f"{RS}.solve_F",
           "g_face = gavg + corr[:, None, :] * n[None]", "g_face = gavg - corr[:, None, :] * n[None]",
           ("P5Dissipation.test_viscous_operator_damps_checkerboard",)),
    Mutant("p=2 interior trace taken from the opposite face", f"{RS}.solve_F", "qminus = face_values[:, f, :]",
           "qminus = face_values[:, (f + mesh.dim) % mesh.nfaces, :]",
           ("P3Reconstruction.test_rhs_second_order_consistent",)),
    Mutant("viscous face nu not averaged", f"{RS}._nu", "0.5 * (nu + nu[..., nb])", "nu",
           ("FastKernels.test_every_compiled_kernel_periodic",)),
    Mutant("Green-Gauss face value at the neighbour, not the face", f"{RS}._cell_gradients",
           "q_face[:, cells] = Q[:, cells] + target * secant", "q_face[:, cells] = Q[:, neighbor]",
           ("P5Gradients.test_green_gauss_uniform_exact", "P5Gradients.test_ns_face_gradient_linear_stretched")),
    Mutant("Green-Gauss face value at the cell centre (stretched grid)", f"{RS}._cell_gradients",
           "q_face[:, cells] = Q[:, cells] + target * secant",
           "q_face[:, cells] = Q[:, cells] + 0.5 * distance * secant",
           ("P5Gradients.test_ns_face_gradient_linear_stretched",)),
    Mutant("source term dropped", f"{RS}.solve_F", "return rhs + claw.source(Q, None)", "return rhs",
           ("XFormulas.test_quasi1d_varying_area_converges",)),
    # ---------------------------------------------------------------- reconstruction
    Mutant("reconstruction missing 1/2", "Reconstruct:cartesian_faces", "faces[:, plus] += 0.5 * width * slope",
           "faces[:, plus] += width * slope", ("P3Reconstruction.test_linear_field_exact",)),
    Mutant("y-slope uses x widths", "Reconstruct:cartesian_faces", "width = mesh.cell_widths[axis]", "width = mesh.cell_widths[0]",
           ("P3Reconstruction.test_linear_field_exact",)),
    Mutant("y-slope along x axis", "Reconstruct:cartesian_faces", "minus, plus = axis, axis + mesh.dim", "minus, plus = 0, mesh.dim",
           ("P3Reconstruction.test_2d_axes_not_mixed",)),
    Mutant("minmod picks the larger slope", "Reconstruct:cartesian_faces", "np.sign(a) * np.minimum(np.abs(a), np.abs(b))",
           "np.sign(a) * np.maximum(np.abs(a), np.abs(b))", ("P3Reconstruction.test_limiter_smooth_monotone",)),
    Mutant("minmod does not vanish at extrema", "Reconstruct:cartesian_faces", "slope = np.where(a * b > 0,", "slope = np.where(a * b > -1e300,",
           ("P3Reconstruction.test_limiter_zero_at_extremum",)),
    Mutant("minmod uniform-mesh distance", "Reconstruct:cartesian_faces", "b = (Q[:, right] - Q) / dr", "b = (Q[:, right] - Q) / dl",
           ("P3Reconstruction.test_linear_field_exact",)),
    Mutant("centered slope one-sided distance", "Reconstruct:cartesian_faces", "slope = (Q[:, right] - Q[:, left]) / (dl + dr)",
           "slope = (Q[:, right] - Q[:, left]) / (2 * dl)", ("P3Reconstruction.test_linear_field_exact",)),
    Mutant("boundary cell takes the far-end neighbour (wrap-around)", "Reconstruct:cartesian_faces", "left = np.where(left >= 0, left, cells)",
           "left = np.where(left >= 0, left, (cells - 1) % mesh.ncells)",
           ("P3Reconstruction.test_no_wraparound_on_nonperiodic_mesh",)),
    # ---------------------------------------------------------------- time integration
    Mutant("rk4 weights", "TimeStepping:TimeStepper.rk4", "k1 + 2 * k2 + 2 * k3 + k4", "k1 + 2 * k2 + k3 + 2 * k4",
           ("P2TimeIntegrator.test_order_scalar",)),
    Mutant("rk4 stage uses wrong k", "TimeStepping:TimeStepper.rk4", "k3 = F(Q + dt / 2 * k2)", "k3 = F(Q + dt / 2 * k1)",
           ("P2TimeIntegrator.test_order_scalar",)),
    Mutant("rk3 stage sign", "TimeStepping:TimeStepper.rk3", "k3 = F(Q - dt * k1 + 2 * dt * k2)",
           "k3 = F(Q + dt * k1 + 2 * dt * k2)", ("P2TimeIntegrator.test_order_scalar",)),
    Mutant("dt: max instead of sum over directions", "TimeStepping:TimeStepper.compute_minimum_dt",
           "rate = np.sum(S / widths + 2.0 * nu / widths ** 2, axis=0)",
           "rate = np.max(S / widths + 2.0 * nu / widths ** 2, axis=0)", ("P2TimeStep.test_eq73",)),
    Mutant("dt: viscous term dropped", "TimeStepping:TimeStepper.compute_minimum_dt",
           "rate = np.sum(S / widths + 2.0 * nu / widths ** 2, axis=0)", "rate = np.sum(S / widths, axis=0)",
           ("P2TimeStep.test_eq73",)),
    Mutant("run() misses output times", "TimeStepping:TimeStepper.run",
           "hit = bool(pending) and pending[0] - t <= dt", "hit = False", ("XStress.test_run_lands_on_output_times",)),
    # ---------------------------------------------------------------- conservation laws
    Mutant("Burgers flux missing 1/2", f"{CL}:Burgers.flux_invisc", "(0.5 * u * u)[:, None]", "(u * u)[:, None]",
           ("XFormulas.test_fluxes",)),
    Mutant("advection char BC inverted", f"{CL}:LinearAdvectionDiffusion.q_boundary",
           "qb + heaviside(self._beta_n(n)) * (u - qb)", "qb + heaviside(-self._beta_n(n)) * (u - qb)",
           ("P2Boundary.test_char_selects_upwind_data",)),
    Mutant("advection dbc diffusive sign", f"{CL}:LinearAdvectionDiffusion.f_boundary",
           "return qb * bn - self.nu * gn", "return qb * bn + self.nu * gn",
           ("P5ViscousBoundary.test_scalar_viscous_bcs",)),
    Mutant("advection face beta not averaged", f"{CL}:LinearAdvectionDiffusion.face_coeffs",
           'return {"beta": 0.5 * (self.beta + self.beta[..., nb])}', 'return {"beta": self.beta}',
           ("P2Conservation.test_rhs_sums_to_zero",)),
    Mutant("Burgers boundary speed sign", f"{CL}:Burgers._speed_boundary", "0.5 * (u + qb) * n", "0.5 * (u - qb) * n",
           ("P2Boundary.test_char_selects_upwind_data",)),
    Mutant("SWE wall does not mirror", f"{CL}:ShallowWater.q_boundary",
           "q[1:] -= 2.0 * np.sum(u[1:] * n, axis=0) * n", "q[1:] -= 1.0 * np.sum(u[1:] * n, axis=0) * n",
           ("P2Boundary.test_shallow_water_wall_is_mirror",)),
    Mutant("SWE pressure missing 1/2", f"{CL}:ShallowWater.flux_invisc", "+= 0.5 * rho * rho", "+= rho * rho",
           ("P2Jacobian.test_jacobian_vs_finite_difference",)),
    Mutant("SWE bed source sign", f"{CL}:ShallowWater.source", "s[1:] = self.grav * u[0] * self.grad_h",
           "s[1:] = -self.grav * u[0] * self.grad_h", ("XFormulas.test_sources",)),
    Mutant("SWE Flather radiation sign", f"{CL}:ShallowWater._flather_state", "+ (rho - rho_e) / np.sqrt",
           "- (rho - rho_e) / np.sqrt", ("FastKernels.test_boundary_data_varying_per_cell",)),
    Mutant("Euler pressure uses gamma", f"{CL}:NavierStokes._prim", "P = (self.gamma - 1.0) * (rhoE",
           "P = self.gamma * (rhoE", ("P2Jacobian.test_jacobian_vs_finite_difference",)),
    Mutant("Euler energy flux missing P", f"{CL}:NavierStokes.flux_invisc", "flux[-1] = (np.asarray(u)[-1] + P) * v",
           "flux[-1] = np.asarray(u)[-1] * v", ("P2Jacobian.test_jacobian_vs_finite_difference",)),
    Mutant("Euler wave speeds without sound", f"{CL}:NavierStokes.wave_speeds", "return vn - c, vn + c",
           "return vn - c, vn", ("P2Jacobian.test_eigendecomposition",)),
    Mutant("Euler subout ignores data", f"{CL}:NavierStokes.q_boundary",
           "return self.to_conservative(rho, v, self._qb(qb, u, 1)[0])", "return self.to_conservative(rho, v, P)",
           ("P2Boundary.test_euler_bc_uses_data",)),
    Mutant("stick wall ignores wall velocity", f"{CL}:NavierStokes.q_boundary",
           "vw = self._qb(np.zeros(d) if qb is None else qb, u, d)", "vw = self._qb(np.zeros(d), u, d)",
           ("P5ViscousBoundary.test_moving_stick_wall_shear",)),
    Mutant("NS bulk viscosity 2/3 -> 1/3", f"{CL}:NavierStokes._stress_heat", "self.mu * 2.0 / 3.0 * div",
           "self.mu * 1.0 / 3.0 * div", ("P5ViscousBoundary.test_ns_flux_visc_matches_reference",)),
    Mutant("NS heat flux sign", f"{CL}:NavierStokes._stress_heat", "return varpi, -self.gamma",
           "return varpi, self.gamma", ("P5ViscousBoundary.test_ns_flux_visc_matches_reference",)),
    Mutant("NS slip wall keeps shear", f"{CL}:NavierStokes._visc_normal", "out[1:-1] = np.sum(vn * n, axis=0) * n",
           "out[1:-1] = vn", ("P5ViscousBoundary.test_ns_slipwall_no_tangential_stress",)),
    Mutant("NS outflow heat flux sign", f"{CL}:NavierStokes._visc_normal", "out[-1] = -np.sum(pi * n, axis=0)",
           "out[-1] = np.sum(pi * n, axis=0)", ("P5ViscousBoundary.test_ns_viscous_bcs",)),
    Mutant("quasi-1D source without 1/A", f"{CL}:QuasiOneDEuler.source", "* self.dAdx / self.A", "* self.dAdx",
           ("XFormulas.test_sources",)),
    Mutant("quasi-1D inflow state without A", f"{CL}:QuasiOneDEuler.q_boundary",
           "return self.A * self.to_conservative(rho_b, v, P_b)", "return self.to_conservative(rho_b, v, P_b)",
           ("P2Boundary.test_quasi1d",)),
    # ---------------------------------------------------------------- eigen.py
    Mutant("Euler left eigenvectors scale", "eigen:euler", "Vi *= g1 / (2.0 * c * c)", "Vi *= g1 / (c * c)",
           ("P2Jacobian.test_eigendecomposition",)),
    Mutant("SWE Jacobian sign", "eigen:shallow_water", "B[1:, 0] = rho * n - vn * v", "B[1:, 0] = rho * n + vn * v",
           ("P2Jacobian.test_jacobian_vs_finite_difference",)),
    # ---------------------------------------------------------------- mesh
    Mutant("simplex normals inward", "mesh:Mesh._compute_geometry", "raw_normals = -gradients",
           "raw_normals = gradients", ("P4MeshSanity.test_one_mesh_per_family",)),
    Mutant("simplex face length factor", "mesh:Mesh._compute_geometry",
           "face_areas = dim * self.cell_volumes[:, None]", "face_areas = (dim - 1) * self.cell_volumes[:, None]",
           ("P4MeshSanity.test_one_mesh_per_family",)),
    Mutant("periodic wrap missing", "mesh:build_cartesian_mesh", "shifted_index[axis] %= cells_per_dim[axis]", "pass",
           ("P2Conservation.test_rhs_sums_to_zero",)),
    # ---------------------------------------------------------------- fast_solver (Python level)
    Mutant("fast: dbc/char codes swapped", "fast_solver:BC_CODES", new="advection dbc <-> char codes",
           patch=_set_attr("fast_solver", "BC_CODES", _swapped_bc_codes), tests=("FastKernels.test_every_boundary_code",)),
    Mutant("fast: bed source skipped", "fast_solver:finish_kernel", new="finish_kernel does nothing",
           patch=_set_attr("fast_solver", "finish_kernel", lambda old: (lambda *a: None)),
           tests=("FastKernels.test_source_offset_and_reference",)),
    Mutant("fast: zero slopes (first order)", "fast_solver:slope_kernel", new="slope_kernel returns zeros",
           patch=_set_attr("fast_solver", "slope_kernel", _zero_slopes),
           tests=("FastKernels.test_every_compiled_kernel_periodic",)),
    Mutant("fast: viscous flag off", "fast_solver:FastRiemannSolver._setup_fast",
           'self._fast_args["viscous"] = bool(np.any(self._fast_args["nu"] != 0.0))',
           'self._fast_args["viscous"] = False', ("FastKernels.test_every_compiled_kernel_periodic",)),
    Mutant("fast: rk4 last stage half step", "fast_solver:FastTimeStepper.rk4", "k4 = F(axpy_kernel(Q, dt, k3))",
           "k4 = F(axpy_kernel(Q, dt / 2, k3))", ("FastSteppers.test_rk_steps_match",)),
    Mutant("fast: rk3 final weights", "fast_solver:rk3_final_kernel", new="rk3 final weights (1, 4, 1)/6 -> (1, 2, 1)/6",
           patch=_set_attr("fast_solver", "rk3_final_kernel",
                           lambda old: (lambda Q, a, k1, k2, k3: Q + a * (k1 + 2 * k2 + k3))),
           tests=("FastSteppers.test_rk_steps_match",)),
    Mutant("fast: dt without cfl", "fast_solver:FastTimeStepper.compute_minimum_dt", "return self.cfl / max(rate, 1e-14)",
           "return 1.0 / max(rate, 1e-14)", ("FastSteppers.test_dt_1d_matches",)),
    Mutant("fast: offset added, not subtracted", "fast_solver:FastRiemannSolver.solve_F",
           "return rhs if self.rhs_offset is None else rhs - self.rhs_offset",
           "return rhs if self.rhs_offset is None else rhs + self.rhs_offset", ("FastSteppers.test_fallbacks",)),
]


def _suite(rt, ids):
    return rt.load_suite(ids=set(ids))


def run(rt=None, verbose=False):
    """Inject every mutant; True if all are killed."""
    if rt is None:
        import run_tests as rt
    t0 = time.perf_counter()
    survivors, stale = [], []
    print(f"\nBug injection: {len(MUTANTS)} mutants")
    for m in MUTANTS:
        rt._MESH_CACHE.clear()
        try:
            undo = inject(m)
        except RuntimeError as e:
            stale.append(str(e))
            continue
        try:
            t = time.perf_counter()
            res = unittest.TextTestRunner(stream=StringIO(), verbosity=0).run(_suite(rt, m.tests))
            dt = time.perf_counter() - t
        finally:
            undo()
            rt._MESH_CACHE.clear()
        if res.testsRun == 0:
            stale.append(f"mutant '{m.name}': no tests matched {m.tests}")
            continue
        bad = [t.id().split(".", 1)[1] for t, _ in res.failures + res.errors]
        if bad:
            if verbose:
                print(f"  killed  {m.name:<42s} by {bad[0]}  ({dt:.2f}s)\n          {m.describe()}")
        else:
            survivors.append(m)
            print(f"  SURVIVED {m.name}: {m.describe()}  (tests {m.tests})")
    for s in stale:
        print(f"  STALE   {s}")
    killed = len(MUTANTS) - len(survivors) - len(stale)
    print(f"killed {killed}/{len(MUTANTS)} mutants in {time.perf_counter() - t0:.2f}s"
          + ("" if not survivors else f"; {len(survivors)} SURVIVED (test gaps)"))
    return not survivors and not stale


if __name__ == "__main__":
    sys.exit(0 if run(verbose="-v" in sys.argv) else 1)
