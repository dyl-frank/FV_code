"""
fast_solver.py -- optional numba-accelerated drop-ins for RiemannSolver and TimeStepper.

AI USAGE DISCLOSURE
-------------------
This file was written by an AI coding assistant (Claude, via Claude Code, model
claude-sonnet-5-5, by Anthropic) at the request of the project author, who directed the
task and supplied the existing code it builds on (CLAW.py, mesh.py, RiemannSolvers.py,
TimeStepping.py). The numerical method is NOT new here: the kernels re-implement the
existing NumPy `RiemannSolver.solve_F` (Rusanov / HLL fluxes, two-point viscous flux,
boundary conditions) in numba, and the claw-specific flux and wave-speed formulas are
copied from CLAW.py.

What was checked (by the assistant): `FastRiemannSolver.solve_F` matches
`RiemannSolver.solve_F` to about 1e-15 relative for LinearAdvectionDiffusion, Burgers and
ShallowWater, 1D and 2D, periodic and with the boundary conditions listed in BC_CODES,
for both fluxes. It was NOT checked on unstructured meshes, and no convergence or physics
studies were run on this file. The author should read and test the code, and disclose AI
assistance as required by the course policy, before relying on or submitting it.

No existing file is modified: import this module and swap the two classes in.

    from fast_solver import FastRiemannSolver, FastTimeStepper

    solver = FastRiemannSolver(claw, type="rusanov", bc={...})   # same arguments as RiemannSolver
    stepper = FastTimeStepper(claw, solver, type="rk4", cfl=0.4) # same arguments as TimeStepper

Unsupported claws / fluxes (e.g. "roe") fall back to the NumPy implementation automatically.
The kernel snapshots claw.nu, claw.beta and the bc dict when the solver is constructed.
"""
import numpy as np
from numba import njit, prange, get_num_threads

from CLAW import LinearAdvectionDiffusion, Burgers, ShallowWater
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

# ====================================================================
# NUMBA KERNELS
# Supports LinearAdvectionDiffusion (kind 0), Burgers (kind 1) and ShallowWater (kind 2)
# with the Rusanov and HLL fluxes. One pass over the cells, no temporaries.
# ====================================================================
LIN, BURG, SWE = 0, 1, 2
RUSANOV, HLL = 0, 1
RHO_MIN = 1e-12

# boundary condition names -> integer codes (0 = unlisted label: plain outflow)
BC_CODES = {
    LIN: {"dbc": 1, "char": 2, "nbc": 3},
    BURG: {"dbc": 1, "char": 2, "out": 3},
    SWE: {"in": 1, "out": 2, "wall": 3},
}


@njit(cache=True)
def _heaviside(s):
    return 1.0 if s >= 0.0 else 0.0


@njit(cache=True)
def _phys_flux(kind, q, n, bn, d, out):
    """Inviscid flux . n  ->  out (m,)."""
    if kind == 0:
        out[0] = q[0] * bn
    elif kind == 1:
        out[0] = 0.5 * q[0] * q[0] * n[0]
    else:
        rho = q[0]
        momn = 0.0
        for k in range(d):
            momn += q[1 + k] * n[k]
        vn = momn / max(rho, RHO_MIN)
        out[0] = momn
        for i in range(d):
            out[1 + i] = q[1 + i] * vn + 0.5 * rho * rho * n[i]


@njit(cache=True)
def _speeds(kind, q, n, bn, d):
    """(lowest signed speed, highest signed speed, largest magnitude) along n."""
    if kind == 0:
        return bn, bn, abs(bn)
    if kind == 1:
        s = q[0] * n[0]
        return s, s, abs(q[0])
    momn = 0.0
    for k in range(d):
        momn += q[1 + k] * n[k]
    vn = momn / max(q[0], RHO_MIN)
    c = np.sqrt(max(q[0], 0.0))
    return vn - c, vn + c, abs(vn) + c


@njit(cache=True)
def _boundary_flux(kind, code, q, n, bn, nu, hl, qb, d, flux):
    """Boundary flux-normal (inviscid - viscous) on a boundary face -> flux (m,)."""
    if code == 0:                                        # unlisted label: outflow
        _phys_flux(kind, q, n, bn, d, flux)
        return
    half = 0.5 * hl                                      # cell center -> face distance
    if kind == 0:
        q0, qb0 = q[0], qb[0]
        if code == 1:                                    # dbc
            flux[0] = qb0 * bn - nu * (qb0 - q0) / half
        elif code == 2:                                  # char
            qf = qb0 + _heaviside(bn) * (q0 - qb0)
            flux[0] = qf * bn - nu * (1.0 - _heaviside(bn)) * (qf - q0) / half
        else:                                            # nbc
            flux[0] = q0 * bn
    elif kind == 1:
        q0, qb0, n0 = q[0], qb[0], n[0]
        if code == 1:                                    # dbc
            flux[0] = 0.5 * qb0 * qb0 * n0 - nu * (qb0 - q0) / half
        elif code == 2:                                  # char
            sp = 0.5 * (q0 + qb0) * n0
            qf = qb0 + _heaviside(sp) * (q0 - qb0)
            flux[0] = 0.5 * qf * qf * n0 - nu * (1.0 - _heaviside(sp)) * (qf - q0) / half
        else:                                            # out
            flux[0] = 0.5 * q0 * q0 * n0
    else:
        if code == 1:                                    # in: flux of the prescribed state
            _phys_flux(kind, qb, n, bn, d, flux)
        elif code == 2:                                  # out
            _phys_flux(kind, q, n, bn, d, flux)
        else:                                            # wall: pressure only
            flux[0] = 0.0
            for i in range(d):
                flux[1 + i] = 0.5 * q[0] * q[0] * n[i]


@njit(parallel=True, fastmath=True, cache=True)
def rhs_kernel(Q, nb, normals, areas, vols, nu, beta, kind, scheme, bc_code, bc_val, nchunk):
    """dQ/dt = -(1/V) sum_f A_f F_n  (without the source term).

    Q (m, ncells); nb, areas, bc_code (nfaces, ncells); normals (d, nfaces, ncells);
    vols, nu (ncells,); beta (d, ncells) (only used for kind 0); bc_val (nfaces, ncells, m).
    """
    m, ncells = Q.shape
    d = normals.shape[0]
    nfaces = nb.shape[0]
    out = np.empty_like(Q)
    chunk = (ncells + nchunk - 1) // nchunk

    for ci in prange(nchunk):
        ql = np.empty(m)
        qr = np.empty(m)
        fl = np.empty(m)
        fr = np.empty(m)
        flux = np.empty(m)
        acc = np.empty(m)
        n = np.empty(d)
        for c in range(ci * chunk, min(ncells, (ci + 1) * chunk)):
            for v in range(m):
                ql[v] = Q[v, c]
                acc[v] = 0.0
            for f in range(nfaces):
                bn = 0.0
                for k in range(d):
                    n[k] = normals[k, f, c]
                    if kind == 0:
                        bn += beta[k, c] * n[k]
                hl = vols[c] / areas[f, c]
                j = nb[f, c]
                if j >= 0:
                    for v in range(m):
                        qr[v] = Q[v, j]
                    _phys_flux(kind, ql, n, bn, d, fl)
                    _phys_flux(kind, qr, n, bn, d, fr)
                    lo_l, hi_l, s_l = _speeds(kind, ql, n, bn, d)
                    lo_r, hi_r, s_r = _speeds(kind, qr, n, bn, d)
                    if scheme == 0:                                  # Rusanov
                        s = max(s_l, s_r)
                        for v in range(m):
                            flux[v] = 0.5 * (fl[v] + fr[v]) - 0.5 * s * (qr[v] - ql[v])
                    else:                                            # HLL
                        s1 = min(lo_l, lo_r)
                        s2 = max(hi_l, hi_r)
                        den = s2 - s1
                        if den == 0.0:
                            den = 1.0
                        for v in range(m):
                            if s1 >= 0.0:
                                flux[v] = fl[v]
                            elif s2 <= 0.0:
                                flux[v] = fr[v]
                            else:
                                flux[v] = (s2 * fl[v] - s1 * fr[v] + s1 * s2 * (qr[v] - ql[v])) / den
                    hr = vols[j] / areas[f, j]
                    coef = 0.5 * (nu[c] + nu[j]) / (0.5 * (hl + hr))
                    for v in range(m):
                        flux[v] -= coef * (qr[v] - ql[v])
                else:
                    _boundary_flux(kind, bc_code[f, c], ql, n, bn, nu[c], hl, bc_val[f, c], d, flux)
                for v in range(m):
                    acc[v] -= flux[v] * areas[f, c] / vols[c]
            for v in range(m):
                out[v, c] = acc[v]
    return out


def default_nchunk():
    return 4 * get_num_threads()


@njit(parallel=True, cache=True)
def dt_kernel(Q, normals, h, beta, kind):
    """min over cells of h / (largest wave speed over the cell's faces)."""
    m, ncells = Q.shape
    d, nfaces = normals.shape[0], normals.shape[1]
    ratio = np.empty(ncells)
    for c in prange(ncells):
        q = np.empty(m)
        n = np.empty(d)
        for v in range(m):
            q[v] = Q[v, c]
        smax = 0.0
        for f in range(nfaces):
            bn = 0.0
            for k in range(d):
                n[k] = normals[k, f, c]
                if kind == 0:
                    bn += beta[k, c] * n[k]
            smax = max(smax, _speeds(kind, q, n, bn, d)[2])
        ratio[c] = h[c] / max(smax, 1e-14)
    return ratio.min()


# ====================================================================
# DROP-IN CLASSES
# ====================================================================
class FastRiemannSolver(RiemannSolver):
    """RiemannSolver whose solve_F runs in a numba kernel (see the module docstring)."""

    def __init__(self, claw, type: str = "rusanov", bc: dict | None = None):
        super().__init__(claw, type, bc)
        self._fast = False
        self._setup_fast()

    def _setup_fast(self):
        claw, mesh = self.claw, self.mesh
        kinds = ((LinearAdvectionDiffusion, LIN), (Burgers, BURG), (ShallowWater, SWE))
        kind = next((k for cls, k in kinds if isinstance(claw, cls)), None)
        scheme = {"rusanov": RUSANOV, "hll": HLL}.get(self.type)
        if kind is None or scheme is None:
            return                                    # unsupported claw / flux: NumPy path

        m, nc, nf, d = claw.n_vars, mesh.ncells, mesh.nfaces, mesh.dim
        bc_code = np.zeros((nf, nc), dtype=np.int64)  # 0 = unlisted label: plain outflow
        bc_val = np.zeros((nf, nc, m))
        for label, (name, qb) in self.bc.items():
            if name not in BC_CODES[kind]:
                claw._check_bc(name)                  # raises a helpful error
                return
            sel = mesh.boundary_labels == label
            bc_code[sel] = BC_CODES[kind][name]
            val = np.asarray(0.0 if qb is None else qb, dtype=float)
            if val.ndim == 1:
                val = val[:, None] if val.size == m else val[None, :]
            bc_val[sel] = np.broadcast_to(val, (m, nc)).T[None].repeat(nf, 0)[sel]

        beta = getattr(claw, "beta", np.zeros((d, 1)))
        self._fast_args = dict(
            nb=np.ascontiguousarray(mesh.neighbor_cell, dtype=np.int64),
            normals=np.ascontiguousarray(mesh.face_normals),
            areas=np.ascontiguousarray(mesh.face_areas),
            vols=np.ascontiguousarray(mesh.cell_volumes),
            nu=np.ascontiguousarray(np.broadcast_to(np.asarray(getattr(claw, "nu", 0.0), float), (nc,))),
            beta=np.ascontiguousarray(np.broadcast_to(np.asarray(beta, float).reshape(d, -1), (d, nc))),
            kind=kind, scheme=scheme, bc_code=bc_code, bc_val=bc_val, nchunk=default_nchunk())
        self._fast_kind = kind
        self._fast_h = np.ascontiguousarray(mesh.cell_widths.min(axis=0))
        self._fast = True

    def solve_F(self, Q):
        if not self._fast:
            return super().solve_F(Q)
        rhs = rhs_kernel(np.ascontiguousarray(Q, dtype=float), **self._fast_args)
        if self._fast_kind == SWE:
            rhs += self.claw.source(Q, None)
        return rhs

    def min_dt_ratio(self, Q):
        """min over cells of h / max wave speed, or None if the NumPy path is in use."""
        if not self._fast:
            return None
        a = self._fast_args
        return float(dt_kernel(np.ascontiguousarray(Q, dtype=float), a["normals"],
                               self._fast_h, a["beta"], self._fast_kind))


class FastTimeStepper(TimeStepper):
    """TimeStepper that takes the CFL time step from the numba kernel when available."""

    def compute_minimum_dt(self):
        ratio_fn = getattr(self.riemann_solver, "min_dt_ratio", None)
        ratio = ratio_fn(self.claw.Q) if ratio_fn else None
        if ratio is None:
            return super().compute_minimum_dt()
        return self.cfl * ratio
