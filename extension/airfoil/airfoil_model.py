"""Steady transonic flow over a NACA 0012 airfoil (test case T20) as a function of uncertain inputs.

The model behind the airfoil UQ study (airfoil_mc.py, airfoil_pce.py). One call of
`run_case(mach, gamma, thickness)` gives the steady Euler solution on the T20 geometry and its
quantities of interest (QoIs).

Setup (as tests/P3.20/p3.20.py): upper half-domain, far field radius R = 5 (cfdedu meshes
nacasym0cfg1-simp-nref{0..5}), labels 1 = symmetry line (slip wall), 2 = airfoil (slip wall),
3 = far field ("subin": free-stream density and velocity). Free stream rho = 1, P = 1, so the
speed of sound is sqrt(gamma) and v = M sqrt(gamma). First-order finite volumes, HLL flux.

Differences from the T20 driver, so that hundreds of runs are affordable:
  * steady state by pseudo-time marching with LOCAL time stepping (each cell its own CFL step;
    Part 1 item 5: the steady state does not depend on the step sizes), stopped when the density
    residual has dropped by `tol` or after `max_iter` iterations;
  * the airfoil thickness is an input: mesh nodes are moved (`morph_thickness`) so the airfoil
    surface becomes y = +-5 t_c (...) with t_c = thickness, smoothly fading to zero displacement
    away from the airfoil; mesh topology and boundary labels are unchanged.

QoIs (all from the converged state; the full airfoil is twice the computed upper half):
    cd          pressure (wave) drag coefficient, 2 F_x / (1/2 rho V^2 c)
    cp_min      minimum surface pressure coefficient (suction peak)
    x_shock     x of the steepest pressure rise on the upper surface (shock position)
    mach_max    maximum Mach number in the field
    cp_surf     Cp at the airfoil cells, ordered by x (vector QoI, for mean / std bands)
"""
import sys
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "base" / "mesh_generation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from CLAW import Euler                                         # noqa: E402
from mesh import Mesh                                          # noqa: E402
from RiemannSolvers import RiemannSolver                       # noqa: E402

RHO_INF, P_INF = 1.0, 1.0
CHORD = 1.0
TC_MESH = 0.12                       # thickness of the airfoil in the provided meshes
MESH_DIR = ROOT / "cfdedu_py" / "mesh" / "meshes"
LABEL_SYM, LABEL_AIRFOIL, LABEL_FAR = 1, 2, 3


# ---------------------------------------------------------------------------- geometry
def naca_half_thickness(x, tc):
    """Upper surface y(x) of a NACA 00xx airfoil of thickness tc (chord 1), 0 outside [0, 1].
    Closed trailing edge (last coefficient -0.1036, y(1) = 0), as in the cfdedu meshes
    (cfdedu/_mesh/_sgndist/create_sgndist_nacasym0.m); the spec's eq. (67) has -0.1015 (open)."""
    x = np.asarray(x, dtype=float)
    xc = np.clip(x, 0.0, 1.0)
    y = 5.0 * tc * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1036 * xc ** 4)
    return np.where((x >= 0.0) & (x <= 1.0 + 1e-12), y, 0.0)


@lru_cache(maxsize=None)
def base_mesh(nref):
    """The provided T20 mesh (R = 5) at refinement nref, read once per process."""
    from convert_cfdedu_mesh import read_cfdedu_simplex_mesh
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_cfdedu_simplex_mesh(MESH_DIR / f"nacasym0cfg1-simp-nref{nref}p1.mat")


def morph_thickness(mesh, tc, decay=0.5):
    """Mesh with the airfoil thickness changed from TC_MESH to tc.

    Node (x, y) moves vertically by  dy = (tc / TC_MESH - 1) y_s(x) w(y),  with y_s the current
    surface and w = max(0, 1 - (y - y_s) / decay)^2: airfoil nodes move exactly onto the new
    surface, the symmetry line (y_s = 0 outside the chord) and the far field do not move.
    """
    if abs(tc - TC_MESH) < 1e-14:
        return mesh
    x, y = mesh.node_coords
    ys = naca_half_thickness(x, TC_MESH)
    w = np.clip(1.0 - (y - ys) / decay, 0.0, 1.0) ** 2
    nodes = np.array([x, y + (tc / TC_MESH - 1.0) * ys * w])
    labels = mesh.boundary_labels.copy()
    new = Mesh(mesh.element_type, nodes, mesh.cell_nodes, labels,
               (mesh.neighbor_cell, mesh.neighbor_face))
    if np.any(new.cell_volumes <= 0):
        raise ValueError(f"thickness {tc} folds the mesh (negative cell volume)")
    return new


# ---------------------------------------------------------------------------- far-field condition
class FarFieldEuler(Euler):
    """Euler with a characteristic far-field condition, "farfield": flux = HLL(u, q_inf).

    Why not T20's "subin" on the whole far field: it fixes rho and v on every far-field face
    (including the outflow half) and takes P from the interior, so nothing fixes the pressure
    level. Marched to steady state, the pressure drifts up over the whole domain (Cp > 0 on the
    entire airfoil after 2e4 iterations) and the residual stalls. The approximate Riemann flux
    between the interior and the free stream lets each characteristic take its value from the side
    it comes from (3 conditions at subsonic inflow, 1 at subsonic outflow), the usual far field.
    """
    BCS = Euler.BCS + ("farfield",)

    def q_boundary(self, u, n, bc, qb=None):
        if bc != "farfield":
            return super().q_boundary(u, n, bc, qb)
        p = self._flatten(qb)
        u = np.asarray(u, dtype=float)
        k = u.shape[1]
        return self.to_conservative(np.full(k, p[0]), np.broadcast_to(p[1:-1, None], (self.d, k)),
                                    np.full(k, p[-1]))

    def f_boundary(self, u, g, n, bc, qb=None, gb=None):
        if bc != "farfield":
            return super().f_boundary(u, g, n, bc, qb, gb)
        return self._hll(np.asarray(u, dtype=float), self.q_boundary(u, n, bc, qb), n)


# ---------------------------------------------------------------------------- steady solver
def _local_dt(claw, mesh, Q, cfl):
    """Per-cell pseudo-time step: cfl h / (d S), the eq. (73) step of each cell on its own."""
    S = np.max([claw.max_wave_speed(mesh.face_normals[:, f], Q) for f in range(mesh.nfaces)], axis=0)
    return cfl * mesh.cell_widths[0] / (mesh.dim * np.maximum(S, 1e-14))


def solve_steady(mach, gamma, mesh, cfl=0.8, tol=1e-6, max_iter=20000, flux="hll", verbose=False):
    """March to steady state with local time stepping (RK4 stages, per-cell dt).
    Returns (claw, info) with info = {iterations, residual (relative), converged, seconds}."""
    c_inf = np.sqrt(gamma * P_INF / RHO_INF)
    v_inf = [mach * c_inf, 0.0]
    claw = FarFieldEuler(mesh, gamma=gamma)
    claw.set_state(RHO_INF, v_inf, P_INF)
    solver = RiemannSolver(claw, type=flux,
                           bc={LABEL_SYM: ("slipwall", None),
                               LABEL_AIRFOIL: ("slipwall", None),
                               LABEL_FAR: ("farfield", (RHO_INF, v_inf, P_INF))})
    F = solver.solve_F
    Q = claw.Q
    t0 = time.perf_counter()
    res0, res, it = None, np.inf, 0
    for it in range(1, max_iter + 1):
        dt = _local_dt(claw, mesh, Q, cfl)[None]
        k1 = F(Q)
        res = float(np.sqrt(np.mean(k1[0] ** 2)))
        res0 = res if res0 is None else res0
        if res0 > 0 and res / res0 < tol:
            break
        k2 = F(Q + 0.5 * dt * k1)
        k3 = F(Q + 0.5 * dt * k2)
        k4 = F(Q + dt * k3)
        Q = Q + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(Q)):
            raise FloatingPointError(f"diverged at iteration {it}")
        if verbose and it % 500 == 0:
            print(f"  iter {it:6d}  residual {res / res0:.3e}")
    claw.Q = Q
    rel = res / res0 if res0 else 0.0
    return claw, dict(iterations=it, residual=rel, converged=rel < tol,
                      seconds=time.perf_counter() - t0)


# ---------------------------------------------------------------------------- quantities of interest
def surface_quantities(claw, mach, gamma):
    """Cp along the airfoil, drag coefficient, suction peak and shock position."""
    mesh = claw.mesh
    rho, mom, v, P = claw._prim(claw.Q)
    q_inf = 0.5 * RHO_INF * (mach * np.sqrt(gamma * P_INF / RHO_INF)) ** 2
    faces, cells = np.nonzero(mesh.boundary_labels == LABEL_AIRFOIL)
    # force on the airfoil: the cell's outward normal points into the airfoil
    Fx = np.sum((P[cells] - P_INF) * mesh.face_normals[0, faces, cells] * mesh.face_areas[faces, cells])
    cd = 2.0 * Fx / (q_inf * CHORD)

    x = mesh.face_centers[0, faces, cells]
    order = np.argsort(x)
    x, cp = x[order], ((P[cells] - P_INF) / q_inf)[order]
    # shock: steepest pressure rise downstream of the suction peak
    i0 = int(np.argmin(cp))
    dcp = np.diff(cp[i0:]) / np.maximum(np.diff(x[i0:]), 1e-12)
    x_shock = float(0.5 * (x[i0:][np.argmax(dcp)] + x[i0:][np.argmax(dcp) + 1])) if dcp.size else np.nan
    c = claw._sound_speed(rho, P)
    return dict(cd=float(cd), cp_min=float(cp.min()), x_shock=x_shock,
                mach_max=float(np.max(np.linalg.norm(v, axis=0) / c)), x_surf=x, cp_surf=cp)


SCALAR_QOIS = ("cd", "cp_min", "x_shock", "mach_max")


def run_case(mach, gamma, thickness=TC_MESH, nref=1, **solver_kw):
    """One model evaluation: steady T20 flow for the given inputs, its QoIs and solver info."""
    mesh = morph_thickness(base_mesh(nref), thickness)
    claw, info = solve_steady(mach, gamma, mesh, **solver_kw)
    out = surface_quantities(claw, mach, gamma)
    out.update(info)
    return out, claw


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="one steady T20 run, timed")
    ap.add_argument("--mach", type=float, default=0.85)
    ap.add_argument("--gamma", type=float, default=1.4)
    ap.add_argument("--thickness", type=float, default=TC_MESH)
    ap.add_argument("--nref", type=int, default=1)
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    out, _ = run_case(a.mach, a.gamma, a.thickness, a.nref, tol=a.tol, verbose=True)
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items() if k not in ("x_surf", "cp_surf")})
