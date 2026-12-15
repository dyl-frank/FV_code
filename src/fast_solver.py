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

Later addition (same assistant, Dec 2026, at the author's request): the "flather" open boundary
for ShallowWater (code 4 in _boundary_flux), added together with the NumPy version in
CLAW.ShallowWater.q_boundary / f_boundary (the only change made to CLAW.py). Checked: numba and
NumPy right-hand sides agree to ~1e-15 (Rusanov and HLL, 1D and 2D, far-field state varying per
cell); at rest the flux equals the "out" flux exactly; a 1D pulse leaves a flat channel without
measurable reflection; the existing Part 2 tests still pass.

Performance revision (same assistant, Dec 2026, at the author's request): the flux kernel is
compiled once per (claw kind, flux scheme, viscous) combination (_rhs_body inlined into
constant-argument wrappers) instead of branching on them at run time; the bed source term and an
optional constant offset (FastRiemannSolver.rhs_offset) are applied in one parallel pass
(finish_kernel); FastTimeStepper does the Runge-Kutta stage arithmetic in parallel loops. Checked:
the 2011 tsunami case gives bit-identical results before and after (3.75x faster per step); all
kinds and fluxes (with and without viscosity, 1D and 2D) still match NumPy to ~1e-15 for the
right-hand side and one RK4 step; the Part 2 tests pass.

Second-order addition (same assistant, Dec 2026, at the author's request): p=2 (piecewise linear,
minmod-limited, Cartesian meshes) in the numba path: slope_kernel computes the slopes, the flux
kernels take face values q_c + (h/2) sig.n (24 compiled variants now: order is a fourth constant).
FastRiemannSolver.recon_ref optionally reconstructs Q - ref instead of Q (used by the tsunami
model to limit the perturbation of the lake at rest, which keeps that state exact). Checks: see
the repository's tests for this addition (numba p=2 vs RiemannSolver p=2 on periodic meshes).

Import this module and swap the two classes in.

    from fast_solver import FastRiemannSolver, FastTimeStepper

    solver = FastRiemannSolver(claw, type="rusanov", bc={...}, p=1)   # same arguments as RiemannSolver
    stepper = FastTimeStepper(claw, solver, type="rk4", cfl=0.4) # same arguments as TimeStepper

Completion (same assistant, Dec 2026, at the author's request): every law in CLAW.py (now also
NavierStokes, Euler and QuasiOneDEuler with all their boundary conditions), slope_method="centered", face-averaged beta for a velocity field that varies in space, and
the eq. (73) time step. FastTimeStepper.dt_rule = "min_width" keeps the earlier time step
(cfl * min h / S), which the tsunami model uses. Checked: tests in run_tests.py compare every
path with NumPy; the shallow-water results are bit-identical to the previous version.

A claw class that overrides a flux, source or boundary method falls back to NumPy, as does p=2 on
a non-Cartesian mesh. Second order on a non-periodic mesh differs from NumPy next to the boundary
(zero slope here, periodic wrap-around there).
The kernel snapshots claw.nu, claw.beta, claw.mu and the bc dict when the solver is constructed.
"""
import numpy as np
from numba import njit, prange, get_num_threads

from CLAW import (LinearAdvectionDiffusion, Burgers, ShallowWater, NavierStokes, Euler,
                  QuasiOneDEuler)
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

# ====================================================================
# NUMBA KERNELS
# LinearAdvectionDiffusion (kind 0), Burgers (kind 1), ShallowWater (kind 2) and the gas
# dynamics equations (kind 3, their own kernel further down) with the Rusanov and HLL
# fluxes. One pass over the cells, no temporaries.
# ====================================================================
LIN, BURG, SWE, GAS = 0, 1, 2, 3
RUSANOV, HLL = 0, 1
RHO_MIN = 1e-12

# boundary condition names -> integer codes (0 = unlisted label: plain outflow)
BC_CODES = {
    LIN: {"dbc": 1, "char": 2, "nbc": 3},
    BURG: {"dbc": 1, "char": 2, "out": 3},
    SWE: {"in": 1, "out": 2, "wall": 3, "flather": 4},
    GAS: {"supin": 1, "supout": 2, "subin": 3, "subout": 4, "slipwall": 5, "stickwall": 6},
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
        elif code == 4:                                  # flather (see CLAW.ShallowWater)
            rho = q[0]
            rho_s = max(rho, RHO_MIN)
            rho_e = qb[0]
            vn = 0.0
            vn_e = 0.0
            for k in range(d):
                vn += q[1 + k] * n[k]
                vn_e += qb[1 + k] * n[k]
            vn = vn / rho_s
            vn_e = vn_e / max(rho_e, RHO_MIN)
            vn_f = vn_e + (rho - rho_e) / np.sqrt(max(rho_e, RHO_MIN))
            flux[0] = rho * vn_f
            for i in range(d):
                mom_f = q[1 + i] + rho * (vn_f - vn) * n[i]      # interior tangential velocity kept
                flux[1 + i] = mom_f * vn_f + 0.5 * rho * rho * n[i]
        else:                                            # wall: pressure only
            flux[0] = 0.0
            for i in range(d):
                flux[1 + i] = 0.5 * q[0] * q[0] * n[i]


@njit(inline="always", fastmath=True)
def _rhs_body(Q, nb, normals, areas, vols, nu, beta, kind, scheme, viscous, bc_code, bc_val, nchunk,
              order2, sig):
    """Body of rhs_kernel. Inlined into one wrapper per (kind, scheme, viscous, order2) below, where
    those four are constants, so the compiled code has no branches for the other cases.
    order2: second-order (piecewise linear) face values q_c + (h/2) sig_c . n from the slopes
    sig (d, m, ncells) of slope_kernel; the viscous flux and boundary faces keep the cell values."""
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
                j = nb[f, c]
                bn = 0.0
                for k in range(d):
                    n[k] = normals[k, f, c]
                    if kind == 0:                        # one velocity per face, shared by both cells
                        bn += (0.5 * (beta[k, c] + beta[k, j]) if j >= 0 else beta[k, c]) * n[k]
                hl = vols[c] / areas[f, c]
                if j >= 0:
                    if order2:                                       # face values of both cells
                        hr2 = 0.5 * vols[j] / areas[f, j]
                        for v in range(m):
                            sl = 0.0
                            sr = 0.0
                            for k in range(d):
                                sl += sig[k, v, c] * n[k]
                                sr += sig[k, v, j] * n[k]
                            ql[v] = Q[v, c] + 0.5 * hl * sl
                            qr[v] = Q[v, j] - hr2 * sr
                    else:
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
                    if viscous:                                      # two-point gradient of the cell values
                        hr = vols[j] / areas[f, j]
                        coef = 0.5 * (nu[c] + nu[j]) / (0.5 * (hl + hr))
                        for v in range(m):
                            flux[v] -= coef * (Q[v, j] - Q[v, c])
                else:
                    if order2:                                       # boundary faces: cell value
                        for v in range(m):
                            ql[v] = Q[v, c]
                    _boundary_flux(kind, bc_code[f, c], ql, n, bn, nu[c], hl, bc_val[f, c], d, flux)
                for v in range(m):
                    acc[v] -= flux[v] * areas[f, c] / vols[c]
            for v in range(m):
                out[v, c] = acc[v]
    return out


# One compiled kernel per (kind, scheme, viscous): the constants let the compiler drop the code of
# the other cases (about 2.5x faster than branching at run time, identical results). Each is
# compiled on first use and cached on disk. Arguments: Q, nb, normals, areas, vols, nu, beta,
# bc_code, bc_val, nchunk.
_P = dict(parallel=True, fastmath=True, cache=True)
@njit(**_P)
def _rhs_lin_rus(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 0, 0, False, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_lin_rus_v(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 0, 0, True, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_lin_hll(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 0, 1, False, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_lin_hll_v(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 0, 1, True, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_burg_rus(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 1, 0, False, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_burg_rus_v(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 1, 0, True, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_burg_hll(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 1, 1, False, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_burg_hll_v(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 1, 1, True, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_swe_rus(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 2, 0, False, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_swe_rus_v(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 2, 0, True, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_swe_hll(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 2, 1, False, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_swe_hll_v(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 2, 1, True, bc, bv, nch, False, sg)
@njit(**_P)
def _rhs_lin_rus_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 0, 0, False, bc, bv, nch, True, sg)
@njit(**_P)
def _rhs_lin_rus_v_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 0, 0, True, bc, bv, nch, True, sg)
@njit(**_P)
def _rhs_lin_hll_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 0, 1, False, bc, bv, nch, True, sg)
@njit(**_P)
def _rhs_lin_hll_v_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 0, 1, True, bc, bv, nch, True, sg)
@njit(**_P)
def _rhs_burg_rus_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 1, 0, False, bc, bv, nch, True, sg)
@njit(**_P)
def _rhs_burg_rus_v_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 1, 0, True, bc, bv, nch, True, sg)
@njit(**_P)
def _rhs_burg_hll_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 1, 1, False, bc, bv, nch, True, sg)
@njit(**_P)
def _rhs_burg_hll_v_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 1, 1, True, bc, bv, nch, True, sg)
@njit(**_P)
def _rhs_swe_rus_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 2, 0, False, bc, bv, nch, True, sg)
@njit(**_P)
def _rhs_swe_rus_v_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 2, 0, True, bc, bv, nch, True, sg)
@njit(**_P)
def _rhs_swe_hll_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 2, 1, False, bc, bv, nch, True, sg)
@njit(**_P)
def _rhs_swe_hll_v_2(Q, nb, nr, ar, vo, nu, be, bc, bv, nch, sg): return _rhs_body(Q, nb, nr, ar, vo, nu, be, 2, 1, True, bc, bv, nch, True, sg)



_RHS_KERNELS = {
    (LIN, RUSANOV, False, False): _rhs_lin_rus,
    (LIN, RUSANOV, True, False): _rhs_lin_rus_v,
    (LIN, HLL, False, False): _rhs_lin_hll,
    (LIN, HLL, True, False): _rhs_lin_hll_v,
    (BURG, RUSANOV, False, False): _rhs_burg_rus,
    (BURG, RUSANOV, True, False): _rhs_burg_rus_v,
    (BURG, HLL, False, False): _rhs_burg_hll,
    (BURG, HLL, True, False): _rhs_burg_hll_v,
    (SWE, RUSANOV, False, False): _rhs_swe_rus,
    (SWE, RUSANOV, True, False): _rhs_swe_rus_v,
    (SWE, HLL, False, False): _rhs_swe_hll,
    (SWE, HLL, True, False): _rhs_swe_hll_v,
    (LIN, RUSANOV, False, True): _rhs_lin_rus_2,
    (LIN, RUSANOV, True, True): _rhs_lin_rus_v_2,
    (LIN, HLL, False, True): _rhs_lin_hll_2,
    (LIN, HLL, True, True): _rhs_lin_hll_v_2,
    (BURG, RUSANOV, False, True): _rhs_burg_rus_2,
    (BURG, RUSANOV, True, True): _rhs_burg_rus_v_2,
    (BURG, HLL, False, True): _rhs_burg_hll_2,
    (BURG, HLL, True, True): _rhs_burg_hll_v_2,
    (SWE, RUSANOV, False, True): _rhs_swe_rus_2,
    (SWE, RUSANOV, True, True): _rhs_swe_rus_v_2,
    (SWE, HLL, False, True): _rhs_swe_hll_2,
    (SWE, HLL, True, True): _rhs_swe_hll_v_2,
}


def rhs_kernel(Q, nb, normals, areas, vols, nu, beta, kind, scheme, viscous, bc_code, bc_val, nchunk,
               sig=None):
    """dQ/dt = -(1/V) sum_f A_f F_n  (without the source term).

    Q (m, ncells); nb, areas, bc_code (nfaces, ncells); normals (d, nfaces, ncells);
    vols, nu (ncells,); beta (d, ncells) (only used for kind 0); bc_val (nfaces, ncells, m).
    viscous is False when nu is zero everywhere (skips the viscous flux).
    sig: slopes (d, m, ncells) from slope_kernel for second order, None for first order.
    """
    order2 = sig is not None
    if not order2:
        sig = _NO_SLOPES
    return _RHS_KERNELS[(kind, scheme, bool(viscous), order2)](Q, nb, normals, areas, vols, nu, beta,
                                                               bc_code, bc_val, nchunk, sig)


_NO_SLOPES = np.zeros((1, 1, 1))


@njit(parallel=True, fastmath=True, cache=True)
def slope_kernel(Q, ref, nb, normals, areas, vols, kind):
    """Minmod-limited slopes (d, m, ncells) of D = Q - ref along each axis of a Cartesian mesh.

    Same slopes as Reconstruct.minmod: one-sided differences to the two neighbours along the axis,
    divided by the distance between the cell centers (mean of the two widths), combined by minmod.
    A cell without a neighbour on one side (boundary) gets slope 0 along that axis (Reconstruct
    wraps around periodically there instead; on periodic meshes the two agree).
    Reconstructing D instead of Q: with ref = a steady state (e.g. a lake at rest), the face values
    are ref (first order) + a limited linear D, so the limiter acts on the perturbation only and
    the reference state is reproduced exactly. ref = zeros gives plain MUSCL on Q.
    Shallow water (kind 2): if a face depth would fall below 10 % of the cell depth, the cell
    falls back to first order (keeps the depth positive)."""
    m, ncells = Q.shape
    d = normals.shape[0]
    nfaces = nb.shape[0]
    sig = np.zeros((d, m, ncells))
    for c in prange(ncells):
        back = np.zeros((d, m))
        fwd = np.zeros((d, m))
        have_b = np.zeros(d, dtype=np.bool_)
        have_f = np.zeros(d, dtype=np.bool_)
        for f in range(nfaces):
            j = nb[f, c]
            if j < 0:
                continue
            k = 0
            for kk in range(1, d):
                if abs(normals[kk, f, c]) > abs(normals[k, f, c]):
                    k = kk
            dist = 0.5 * (vols[c] / areas[f, c] + vols[j] / areas[f, j])
            if normals[k, f, c] > 0.0:
                have_f[k] = True
                for v in range(m):
                    fwd[k, v] = ((Q[v, j] - ref[v, j]) - (Q[v, c] - ref[v, c])) / dist
            else:
                have_b[k] = True
                for v in range(m):
                    back[k, v] = ((Q[v, c] - ref[v, c]) - (Q[v, j] - ref[v, j])) / dist
        for k in range(d):
            if have_b[k] and have_f[k]:
                for v in range(m):
                    a, b = back[k, v], fwd[k, v]
                    if a * b > 0.0:
                        sig[k, v, c] = a if abs(a) < abs(b) else b
        if kind == 2:                                            # depth positivity
            ok = True
            for f in range(nfaces):
                s = 0.0
                for k in range(d):
                    s += sig[k, 0, c] * normals[k, f, c]
                if Q[0, c] + 0.5 * vols[c] / areas[f, c] * s < 0.1 * Q[0, c]:
                    ok = False
            if not ok:
                for k in range(d):
                    for v in range(m):
                        sig[k, v, c] = 0.0
    return sig


# ====================================================================
# GAS DYNAMICS (NavierStokes, Euler, QuasiOneDEuler): q = [rho, rho v, rho E]
# ====================================================================
@njit(cache=True)
def _gas_flux(q, n, d, gam, out):
    """Inviscid flux . n -> out; returns (v . n, sound speed, pressure)."""
    r = max(q[0], RHO_MIN)
    vn = 0.0
    mv = 0.0
    momn = 0.0
    for k in range(d):
        v = q[1 + k] / r
        vn += v * n[k]
        mv += q[1 + k] * v
        momn += q[1 + k] * n[k]
    P = (gam - 1.0) * (q[d + 1] - 0.5 * mv)
    out[0] = momn
    for i in range(d):
        out[1 + i] = q[1 + i] * vn + P * n[i]
    out[d + 1] = (q[d + 1] + P) * vn
    return vn, np.sqrt(max(gam * P / r, 0.0)), P


@njit(cache=True)
def _gas_numflux(scheme, ql, qr, n, d, gam, fl, fr, out):
    """Numerical flux (0 Rusanov, 1 HLL) -> out."""
    m = d + 2
    vnl, cl, _ = _gas_flux(ql, n, d, gam, fl)
    vnr, cr, _ = _gas_flux(qr, n, d, gam, fr)
    if scheme == 0:
        s = max(abs(vnl - cl), abs(vnl + cl), abs(vnr - cr), abs(vnr + cr))
        for v in range(m):
            out[v] = 0.5 * (fl[v] + fr[v]) - 0.5 * s * (qr[v] - ql[v])
    else:
        s1 = min(vnl - cl, vnr - cr)
        s2 = max(vnl + cl, vnr + cr)
        den = s2 - s1
        if den == 0.0:
            den = 1.0
        for v in range(m):
            if s1 >= 0.0:
                out[v] = fl[v]
            elif s2 <= 0.0:
                out[v] = fr[v]
            else:
                out[v] = (s2 * fl[v] - s1 * fr[v] + s1 * s2 * (qr[v] - ql[v])) / den


@njit(cache=True)
def _gas_qb(code, q, n, data, A, d, gam, out):
    """Boundary state q^B (see NavierStokes / QuasiOneDEuler.q_boundary). data = [rho, v, P];
    A = duct area (1 except quasi-1D, where the interior q already carries it)."""
    r = max(q[0], RHO_MIN)
    mv = 0.0
    vn = 0.0
    for k in range(d):
        v = q[1 + k] / r
        mv += q[1 + k] * v
        vn += v * n[k]
    P = (gam - 1.0) * (q[d + 1] - 0.5 * mv)
    if code == 2:                                            # supout
        for i in range(d + 2):
            out[i] = q[i]
        return
    rho = q[0]
    scale = 1.0
    if code == 1 or code == 3 or code == 7:                  # supin, subin, quasi-1D subin
        rho = data[0]
        if code != 3:                                        # (subin keeps the interior pressure)
            P = data[d + 1]
        scale = A
    elif code == 4:                                          # subout
        P = A * data[d + 1]
    v2 = 0.0
    for k in range(d):
        if code == 1 or code == 3 or code == 6:
            v = data[1 + k]
        elif code == 5:
            v = q[1 + k] / r - vn * n[k]
        else:
            v = q[1 + k] / r
        out[1 + k] = rho * v
        v2 += v * v
    out[0] = rho
    out[d + 1] = P / (gam - 1.0) + 0.5 * rho * v2
    for i in range(d + 2):
        out[i] = scale * out[i]


@njit(cache=True)
def _stress_heat(u, g, d, mu, Pr, gam, varpi, pi):
    """Shear stress varpi (d, d) and heat flux pi (d,) from u and its gradient g (m, d)."""
    r = max(u[0], RHO_MIN)
    E = u[d + 1] / r
    v2 = 0.0
    for i in range(d):
        v2 += (u[1 + i] / r) * (u[1 + i] / r)
    div = 0.0
    for i in range(d):
        for j in range(d):
            varpi[i, j] = (g[1 + i, j] - (u[1 + i] / r) * g[0, j]) / r
        div += varpi[i, i]
    for i in range(d):
        for j in range(i, d):
            s = mu * (varpi[i, j] + varpi[j, i])
            if i == j:
                s -= mu * 2.0 / 3.0 * div
            varpi[i, j] = s
            varpi[j, i] = s
    for j in range(d):
        vg = 0.0
        for i in range(d):
            vg += (u[1 + i] / r) * g[1 + i, j]
        pi[j] = -gam * mu / Pr * (g[d + 1, j] - vg - (E - v2) * g[0, j]) / r


@njit(parallel=True, cache=True)
def gas_gradient_kernel(Q, nb, normals, areas, vols, bc_code, bdata, A, gam, nchunk, widths, cart):
    """Green-Gauss gradients (m, d, ncells), boundary faces using q^B. On Cartesian meshes (cart) an
    interior face value is the quadratic through the cell, its neighbour and a third cell (behind
    the cell, or beyond the neighbour next to a boundary) evaluated at the face; with only two cells
    it is the linear interpolation by distance. Same formula as RiemannSolver._cell_gradients."""
    m, ncells = Q.shape
    nfaces, d = nb.shape[0], normals.shape[0]
    G = np.zeros((m, d, ncells))
    chunk = (ncells + nchunk - 1) // nchunk
    for ci in prange(nchunk):
        q = np.empty(m)
        qf = np.empty(m)
        n = np.empty(d)
        for c in range(ci * chunk, min(ncells, (ci + 1) * chunk)):
            for v in range(m):
                q[v] = Q[v, c]
            for f in range(nfaces):
                j = nb[f, c]
                for k in range(d):
                    n[k] = normals[k, f, c]
                if bc_code[f, c] > 0:
                    _gas_qb(bc_code[f, c], q, n, bdata[f, c], A[c], d, gam, qf)
                elif cart and j >= 0:
                    ax = f % d
                    wc, wj = widths[ax, c], widths[ax, j]
                    dist = 0.5 * (wc + wj)
                    tgt = 0.5 * wc
                    third = nb[(f + d) % nfaces, c]
                    behind = third >= 0
                    if not behind:
                        third = nb[f, j]
                    for v in range(m):
                        qf[v] = Q[v, c] + tgt * (Q[v, j] - Q[v, c]) / dist
                    if third >= 0 and third != c and third != j:
                        wk = widths[ax, third]
                        if behind:
                            tp = -0.5 * (wc + wk)
                        else:
                            tp = dist + 0.5 * (wj + wk)
                        for v in range(m):
                            secant = (Q[v, j] - Q[v, c]) / dist
                            curv = ((Q[v, third] - Q[v, c]) / tp - secant) / (tp - dist)
                            qf[v] += tgt * (tgt - dist) * curv
                else:
                    for v in range(m):
                        qf[v] = 0.5 * (q[v] + Q[v, j if j >= 0 else c])
                for v in range(m):
                    for k in range(d):
                        G[v, k, c] += qf[v] * n[k] * (areas[f, c] / vols[c])
    return G


@njit(parallel=True, cache=True)
def gas_rhs_kernel(Q, nb, normals, areas, vols, bc_code, bdata, A, dAdx, gam, mu, Pr, scheme,
                   sig, order2, G, nchunk):
    """dQ/dt of the gas dynamics equations (including the quasi-1D source).
    sig: slopes (d, m, ncells) if order2; G: gradients (m, d, ncells), used if mu > 0."""
    m, ncells = Q.shape
    nfaces, d = nb.shape[0], normals.shape[0]
    out = np.empty_like(Q)
    viscous = mu > 0.0
    chunk = (ncells + nchunk - 1) // nchunk
    for ci in prange(nchunk):
        q = np.empty(m)
        ql = np.empty(m)
        qr = np.empty(m)
        fl = np.empty(m)
        fr = np.empty(m)
        flux = np.empty(m)
        qb = np.empty(m)
        um = np.empty(m)
        acc = np.empty(m)
        n = np.empty(d)
        g = np.empty((m, d))
        corr = np.empty(m)
        varpi = np.empty((d, d))
        pi = np.empty(d)
        for c in range(ci * chunk, min(ncells, (ci + 1) * chunk)):
            for v in range(m):
                q[v] = Q[v, c]
                acc[v] = 0.0
            for f in range(nfaces):
                j = nb[f, c]
                for k in range(d):
                    n[k] = normals[k, f, c]
                hl = vols[c] / areas[f, c]
                if j >= 0:
                    for v in range(m):
                        ql[v] = q[v]
                        qr[v] = Q[v, j]
                    if order2:
                        hr2 = 0.5 * vols[j] / areas[f, j]
                        for v in range(m):
                            sl = 0.0
                            sr = 0.0
                            for k in range(d):
                                sl += sig[k, v, c] * n[k]
                                sr += sig[k, v, j] * n[k]
                            ql[v] = q[v] + 0.5 * hl * sl
                            qr[v] = Q[v, j] - hr2 * sr
                    _gas_numflux(scheme, ql, qr, n, d, gam, fl, fr, flux)
                    if viscous:
                        dist = 0.5 * (hl + vols[j] / areas[f, j])
                        for v in range(m):
                            um[v] = 0.5 * (q[v] + Q[v, j])
                            gn = 0.0
                            for k in range(d):
                                g[v, k] = 0.5 * (G[v, k, c] + G[v, k, j])
                                gn += g[v, k] * n[k]
                            corr[v] = (Q[v, j] - q[v]) / dist - gn
                            for k in range(d):
                                g[v, k] += corr[v] * n[k]
                        _stress_heat(um, g, d, mu, Pr, gam, varpi, pi)
                        r = max(um[0], RHO_MIN)
                        for i in range(d):
                            tn = 0.0
                            for k in range(d):
                                tn += varpi[i, k] * n[k]
                            flux[1 + i] -= tn
                        for k in range(d):
                            e = -pi[k]
                            for i in range(d):
                                e += (um[1 + i] / r) * varpi[i, k]
                            flux[d + 1] -= e * n[k]
                else:
                    code = bc_code[f, c]
                    if code == 0 or code == 2:               # unlisted label, supout
                        _gas_flux(q, n, d, gam, flux)
                    else:
                        _gas_qb(code, q, n, bdata[f, c], A[c], d, gam, qb)
                        if code == 1:                        # supin
                            _gas_flux(qb, n, d, gam, flux)
                        elif code == 3 or code == 4 or code == 7:   # subin, subout: HLL
                            _gas_numflux(1, q, qb, n, d, gam, fl, fr, flux)
                        elif code == 5:                      # slipwall: pressure only
                            P = _gas_flux(q, n, d, gam, flux)[2]
                            flux[0] = 0.0
                            for i in range(d):
                                flux[1 + i] = P * n[i]
                            flux[d + 1] = 0.0
                        else:                                # stickwall
                            _gas_flux(qb, n, d, gam, flux)
                        if viscous and code != 1:
                            for v in range(m):
                                dq = (qb[v] - q[v]) / (0.5 * hl)
                                gn = 0.0
                                for k in range(d):
                                    gn += G[v, k, c] * n[k]
                                for k in range(d):
                                    g[v, k] = G[v, k, c] + (dq - gn) * n[k]
                            _stress_heat(qb, g, d, mu, Pr, gam, varpi, pi)
                            r = max(qb[0], RHO_MIN)
                            if code == 4:                    # out: heat flux only
                                for k in range(d):
                                    flux[d + 1] -= -pi[k] * n[k]
                            else:
                                ntn = 0.0
                                work = 0.0
                                for i in range(d):
                                    tn = 0.0
                                    for k in range(d):
                                        tn += varpi[i, k] * n[k]
                                    ntn += tn * n[i]
                                    work += (qb[1 + i] / r) * tn
                                    if code != 5:            # adiabatic
                                        flux[1 + i] -= tn
                                if code == 5:                # symmetry: (n . varpi n) n
                                    for i in range(d):
                                        flux[1 + i] -= ntn * n[i]
                                else:
                                    flux[d + 1] -= work
                for v in range(m):
                    acc[v] -= flux[v] * areas[f, c] / vols[c]
            r = max(q[0], RHO_MIN)                           # quasi-1D source P dA/dx
            if dAdx[c] != 0.0:
                mv = 0.0
                for k in range(d):
                    mv += q[1 + k] * (q[1 + k] / r)
                acc[1] += (gam - 1.0) * (q[d + 1] - 0.5 * mv) * dAdx[c] / A[c]
            for v in range(m):
                out[v, c] = acc[v]
    return out


@njit(parallel=True, cache=True)
def centered_slope_kernel(Q, ref, nb, normals, areas, vols):
    """Unlimited MUSCL slopes (d, m, ncells) of Q - ref: centred differences, and in a cell that lacks
    a neighbour on one side the one-sided three-point derivative (Reconstruct.cartesian_faces,
    slope_method "unlim_MUSCL"; this module also calls it "centered"); zero in an isolated cell."""
    m, ncells = Q.shape
    d, nfaces = normals.shape[0], nb.shape[0]
    sig = np.zeros((d, m, ncells))
    for c in prange(ncells):
        for k in range(d):
            jb = -1
            jf = -1
            db = 0.0
            df = 0.0
            for f in range(nfaces):
                j = nb[f, c]
                if j < 0 or abs(normals[k, f, c]) < 0.5:
                    continue
                dist = 0.5 * (vols[c] / areas[f, c] + vols[j] / areas[f, j])
                if normals[k, f, c] > 0.0:
                    jf, df = j, dist
                else:
                    jb, db = j, dist
            if jb >= 0 and jf >= 0:
                for v in range(m):
                    sig[k, v, c] = ((Q[v, jf] - ref[v, jf]) - (Q[v, jb] - ref[v, jb])) / (db + df)
            elif jb >= 0 or jf >= 0:
                # boundary cell: derivative at its centre of the quadratic through it and the next two
                # cells inward (two-point slope if only one is available), as Reconstruct.cartesian_faces
                j1, h1, sgn = (jf, df, 1.0) if jf >= 0 else (jb, db, -1.0)
                j2 = -1
                h2 = 0.0
                for f in range(nfaces):
                    j = nb[f, j1]
                    if j < 0 or j == c or abs(normals[k, f, j1]) < 0.5:
                        continue
                    if normals[k, f, j1] * sgn > 0.0:
                        j2 = j
                        h2 = 0.5 * (vols[j1] / areas[f, j1] + vols[j] / areas[f, j])
                for v in range(m):
                    s1 = ((Q[v, j1] - ref[v, j1]) - (Q[v, c] - ref[v, c])) / (sgn * h1)
                    if j2 >= 0:
                        s2 = ((Q[v, j2] - ref[v, j2]) - (Q[v, j1] - ref[v, j1])) / (sgn * h2)
                        sig[k, v, c] = s1 - h1 * (s2 - s1) / (h1 + h2)
                    else:
                        sig[k, v, c] = s1
    return sig


@njit(parallel=True, cache=True)
def eq73_rate_kernel(Q, normals, widths, beta, nu, kind, gam, hcube):
    """max over cells of sum_k (S_k / dx_k + 2 nu / dx_k^2), eq. (73)."""
    m, ncells = Q.shape
    d, nfaces = normals.shape[0], normals.shape[1]
    rate = np.empty(ncells)
    for c in prange(ncells):
        n = np.empty(d)
        sp = np.empty(nfaces)
        q = np.empty(m)
        fl = np.empty(m)
        for v in range(m):
            q[v] = Q[v, c]
        for f in range(nfaces):
            bn = 0.0
            for k in range(d):
                n[k] = normals[k, f, c]
                if kind == 0:
                    bn += beta[k, c] * n[k]
            if kind == 3:
                vn, a, _ = _gas_flux(q, n, d, gam, fl)
                sp[f] = abs(vn) + a
            else:
                sp[f] = _speeds(kind, q, n, bn, d)[2]
        r = 0.0
        for k in range(d):
            if hcube:
                S = max(sp[k], sp[k + d])
            else:
                S = sp.max()
            r += S / widths[k, c] + 2.0 * nu[c] / widths[k, c] ** 2
        rate[c] = r
    return rate.max()


def default_nchunk():
    return 4 * get_num_threads()


# Post-processing and Runge-Kutta stage kernels. No fastmath: each element is computed with the
# same operations in the same order as the NumPy expressions they replace, so results are identical.
@njit(parallel=True, cache=True)
def finish_kernel(rhs, Q, grav, grad_h, add_source, offset, has_offset):
    """In place: rhs[1+i] += grav * Q[0] * grad_h[i] (shallow-water bed source, if add_source),
    then rhs -= offset (if has_offset). grad_h is (d, ncells) (a broadcast view is fine)."""
    m, ncells = rhs.shape
    d = grad_h.shape[0]
    for c in prange(ncells):
        if add_source:
            g = grav * Q[0, c]
            for i in range(d):
                rhs[1 + i, c] = rhs[1 + i, c] + g * grad_h[i, c]
        if has_offset:
            for v in range(m):
                rhs[v, c] = rhs[v, c] - offset[v, c]


@njit(parallel=True, cache=True)
def axpy_kernel(Q, a, K):
    """Q + a * K."""
    out = np.empty_like(Q)
    m, n = Q.shape
    for c in prange(n):
        for v in range(m):
            out[v, c] = Q[v, c] + a * K[v, c]
    return out


@njit(parallel=True, cache=True)
def rk3_stage2_kernel(Q, dt, k1, k2):
    """Q - dt * k1 + 2 * dt * k2."""
    out = np.empty_like(Q)
    m, n = Q.shape
    b = 2 * dt
    for c in prange(n):
        for v in range(m):
            out[v, c] = (Q[v, c] - dt * k1[v, c]) + b * k2[v, c]
    return out


@njit(parallel=True, cache=True)
def rk3_final_kernel(Q, a, k1, k2, k3):
    """Q + a * (k1 + 4 k2 + k3)."""
    out = np.empty_like(Q)
    m, n = Q.shape
    for c in prange(n):
        for v in range(m):
            out[v, c] = Q[v, c] + a * ((k1[v, c] + 4 * k2[v, c]) + k3[v, c])
    return out


@njit(parallel=True, cache=True)
def rk4_final_kernel(Q, a, k1, k2, k3, k4):
    """Q + a * (k1 + 2 k2 + 2 k3 + k4)."""
    out = np.empty_like(Q)
    m, n = Q.shape
    for c in prange(n):
        for v in range(m):
            out[v, c] = Q[v, c] + a * (((k1[v, c] + 2 * k2[v, c]) + 2 * k3[v, c]) + k4[v, c])
    return out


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

    def __init__(self, claw, type: str = "rusanov", bc: dict | None = None, p=1, slope_method="minmod"):
        super().__init__(claw, type, bc, p=p, slope_method=slope_method)
        self._fast = False
        self._setup_fast()

    # optional reference state (m, ncells) for second order: the slopes are those of Q - recon_ref
    # (see slope_kernel). None = plain MUSCL on Q. Only used by the numba path.
    recon_ref = None

    def _setup_fast(self):
        claw, mesh = self.claw, self.mesh
        kinds = ((LinearAdvectionDiffusion, LIN), (Burgers, BURG), (ShallowWater, SWE),
                 (QuasiOneDEuler, GAS), (Euler, GAS), (NavierStokes, GAS))
        base, kind = next(((cls, k) for cls, k in kinds if isinstance(claw, cls)), (None, None))
        scheme = {"rusanov": RUSANOV, "hll": HLL}.get(self.type)
        methods = ("flux_invisc", "flux_visc", "source", "f_boundary", "q_boundary", "wave_speeds",
                   "max_wave_speed", "_prim", "_split")
        if kind is None or scheme is None or any(
                getattr(type(claw), a, None) is not getattr(base, a, None) for a in methods):
            return                                    # unknown or modified law: NumPy path
        if self.p == 2 and (self.slope_method not in ("minmod", "centered", "unlim_MUSCL")
                            or mesh.element_type != "hcube"):
            return                                    # numba second order: Cartesian meshes only

        m, nc, nf, d = claw.n_vars, mesh.ncells, mesh.nfaces, mesh.dim
        bc_code = np.zeros((nf, nc), dtype=np.int64)  # 0 = unlisted label: plain outflow
        bc_val = np.zeros((nf, nc, m))
        for label, (name, qb) in self.bc.items():
            if name not in BC_CODES[kind]:
                claw._check_bc(name)                  # raises a helpful error
                return
            sel = mesh.boundary_labels == label
            bc_code[sel] = BC_CODES[kind][name]
            if kind == GAS:
                claw._check_bc(name)
                if name == "subin" and isinstance(claw, QuasiOneDEuler):
                    bc_code[sel] = 7        # velocity from the interior, rho and P prescribed
                continue
            val = np.asarray(0.0 if qb is None else qb, dtype=float)
            if val.ndim == 1:
                val = val[:, None] if val.size == m else val[None, :]
            bc_val[sel] = np.broadcast_to(val, (m, nc)).T[None].repeat(nf, 0)[sel]

        widths = np.ascontiguousarray(mesh.cell_widths, dtype=float)
        nu = np.asarray(getattr(claw, "nu", 0.0), float)
        self._dt_args = dict(
            normals=np.ascontiguousarray(mesh.face_normals), widths=widths,
            nu=np.ascontiguousarray(np.broadcast_to(nu, (nc,))),
            kind=kind, gam=float(getattr(claw, "gamma", 0.0)), hcube=mesh.element_type == "hcube")
        self._fast_h = np.ascontiguousarray(mesh.cell_widths.min(axis=0))
        self._fast_kind = kind
        if kind == GAS:
            self._setup_gas(scheme, bc_code)
            self._dt_args["beta"] = np.zeros((d, nc))
            self._fast = True
            return

        beta = getattr(claw, "beta", np.zeros((d, 1)))
        self._fast_args = dict(
            nb=np.ascontiguousarray(mesh.neighbor_cell, dtype=np.int64),
            normals=np.ascontiguousarray(mesh.face_normals),
            areas=np.ascontiguousarray(mesh.face_areas),
            vols=np.ascontiguousarray(mesh.cell_volumes),
            nu=np.ascontiguousarray(np.broadcast_to(np.asarray(getattr(claw, "nu", 0.0), float), (nc,))),
            beta=np.ascontiguousarray(np.broadcast_to(np.asarray(beta, float).reshape(d, -1), (d, nc))),
            kind=kind, scheme=scheme, bc_code=bc_code, bc_val=bc_val, nchunk=default_nchunk())
        self._fast_args["viscous"] = bool(np.any(self._fast_args["nu"] != 0.0))
        self._dt_args["beta"] = self._fast_args["beta"]
        self._fast = True

    def _setup_gas(self, scheme, bc_code):
        """Arguments of the gas kernels; bdata[f, c] = prescribed [rho, v, P] of that face."""
        claw, mesh = self.claw, self.mesh
        nc, nf, d = mesh.ncells, mesh.nfaces, mesh.dim
        self._gas_cart = bool(mesh.is_cartesian or mesh.cartesian_axes)   # as RiemannSolver._cell_gradients
        quasi = isinstance(claw, QuasiOneDEuler)
        bdata = np.zeros((nf, nc, d + 2))
        for label, (name, qb) in self.bc.items():
            if hasattr(claw, "_flatten"):
                qb = claw._flatten(qb)
            val = np.asarray(0.0 if qb is None else qb, dtype=float)
            if val.ndim < 2:
                val = val.reshape(-1, 1)
            full = val.shape[0] == d + 2                  # nested (rho, v, P) form
            if name == "supin" or (quasi and name in ("subin", "subout")):
                slots = slice(0, d + 2)
            elif name == "subin":
                slots, val = slice(0, d + 1), val[:d + 1] if full and hasattr(claw, "_flatten") else val
            elif name == "subout":
                slots, val = slice(d + 1, d + 2), val[-1:] if full and hasattr(claw, "_flatten") else val[:1]
            elif name == "stickwall":
                if qb is None:
                    val = np.zeros((d, 1))
                slots = slice(1, d + 1)
            else:                                         # supout, slipwall: no data
                continue
            sel = mesh.boundary_labels == label
            data = np.broadcast_to(val, (slots.stop - slots.start, nc))
            cells = np.broadcast_to(data.T[None], (nf,) + data.T.shape)
            bdata[..., slots][sel] = cells[sel]
        one = np.ones(nc)
        self._gas_args = dict(
            nb=np.ascontiguousarray(mesh.neighbor_cell, dtype=np.int64),
            normals=np.ascontiguousarray(mesh.face_normals),
            areas=np.ascontiguousarray(mesh.face_areas),
            vols=np.ascontiguousarray(mesh.cell_volumes),
            bc_code=bc_code, bdata=bdata,
            A=np.ascontiguousarray(claw.A) if quasi else one,
            dAdx=np.ascontiguousarray(claw.dAdx) if quasi else np.zeros(nc))
        self._gas_scheme, self._gas_nchunk = scheme, default_nchunk()

    def _slopes(self, Q, a):
        ref = self.recon_ref if self.recon_ref is not None else self._zero_ref(Q)
        if self.slope_method in ("centered", "unlim_MUSCL"):
            return centered_slope_kernel(Q, ref, a["nb"], a["normals"], a["areas"], a["vols"])
        return slope_kernel(Q, ref, a["nb"], a["normals"], a["areas"], a["vols"], self._fast_kind)

    def _solve_gas(self, Q):
        a, claw, m = self._gas_args, self.claw, Q.shape[0]
        d = m - 2
        order2 = self.p == 2
        sig = self._slopes(Q, a) if order2 else _NO_SLOPES
        mu, gam = float(claw.mu), float(claw.gamma)
        if mu > 0.0:
            G = gas_gradient_kernel(Q, a["nb"], a["normals"], a["areas"], a["vols"], a["bc_code"],
                                    a["bdata"], a["A"], gam, self._gas_nchunk,
                                    self._dt_args["widths"], self._gas_cart)
        else:
            G = np.zeros((1, d, 1))
        rhs = gas_rhs_kernel(Q, **a, gam=gam, mu=mu, Pr=float(claw.Pr), scheme=self._gas_scheme,
                             sig=sig, order2=order2, G=G, nchunk=self._gas_nchunk)
        return rhs if self.rhs_offset is None else rhs - self.rhs_offset

    # optional constant (m, ncells) array subtracted from every right-hand side, e.g. the rhs of a
    # rest state for a well-balanced perturbation scheme; applied in the same parallel pass as the source
    rhs_offset = None

    def solve_F(self, Q):
        if not self._fast:
            rhs = super().solve_F(Q)
            return rhs if self.rhs_offset is None else rhs - self.rhs_offset
        Q = np.ascontiguousarray(Q, dtype=float)
        if self._fast_kind == GAS:
            return self._solve_gas(Q)
        sig = self._slopes(Q, self._fast_args) if self.p == 2 else None
        rhs = rhs_kernel(Q, **self._fast_args, sig=sig)
        swe = self._fast_kind == SWE
        off = self.rhs_offset
        if swe or off is not None:
            gh = (np.broadcast_to(np.asarray(self.claw.grad_h, dtype=float), (Q.shape[0] - 1, Q.shape[1]))
                  if swe else np.zeros((0, Q.shape[1])))
            finish_kernel(rhs, Q, float(getattr(self.claw, "grav", 0.0)), gh, swe,
                          off if off is not None else rhs, off is not None)
        return rhs

    def _zero_ref(self, Q):
        z = getattr(self, "_zeros", None)
        if z is None or z.shape != Q.shape:
            z = self._zeros = np.zeros_like(Q)
        return z

    def min_dt_ratio(self, Q):
        """min over cells of h / max wave speed, or None if the NumPy path is in use."""
        if not self._fast or self._fast_kind == GAS:
            return None
        a = self._fast_args
        return float(dt_kernel(np.ascontiguousarray(Q, dtype=float), a["normals"],
                               self._fast_h, a["beta"], self._fast_kind))

    def eq73_rate(self, Q):
        """max over cells of the eq. (73) rate, or None if the NumPy path is in use."""
        if not self._fast:
            return None
        return float(eq73_rate_kernel(np.ascontiguousarray(Q, dtype=float), **self._dt_args))


class FastTimeStepper(TimeStepper):
    """TimeStepper that takes the CFL time step from the numba kernel when available."""

    # "eq73": the time step of TimeStepper. "min_width": cfl * min over cells of h / S, which
    # ignores the sum over directions and viscosity (larger in 2D); the tsunami model keeps it.
    dt_rule = "eq73"

    def compute_minimum_dt(self):
        if self.dt_rule == "min_width":
            ratio_fn = getattr(self.riemann_solver, "min_dt_ratio", None)
            ratio = ratio_fn(self.claw.Q) if ratio_fn else None
            if ratio is not None:
                return self.cfl * ratio
        rate_fn = getattr(self.riemann_solver, "eq73_rate", None)
        rate = rate_fn(self.claw.Q) if rate_fn else None
        if rate is None:
            return super().compute_minimum_dt()
        return self.cfl / max(rate, 1e-14)

    # Runge-Kutta stages as parallel numba loops (same arithmetic as TimeStepper, no NumPy temporaries)
    def explicit_euler(self, dt):
        if np.ndim(dt):                                      # local time steps: NumPy arithmetic
            return super().explicit_euler(dt)
        Q = np.ascontiguousarray(self.claw.Q, dtype=float)
        self.claw.Q = axpy_kernel(Q, dt, self.riemann_solver.solve_F(Q))

    def rk3(self, dt):
        if np.ndim(dt):                                      # local time steps: NumPy arithmetic
            return super().rk3(dt)
        Q = np.ascontiguousarray(self.claw.Q, dtype=float)
        F = self.riemann_solver.solve_F
        k1 = F(Q)
        k2 = F(axpy_kernel(Q, dt / 2, k1))
        k3 = F(rk3_stage2_kernel(Q, dt, k1, k2))
        self.claw.Q = rk3_final_kernel(Q, dt / 6, k1, k2, k3)

    def rk4(self, dt):
        if np.ndim(dt):                                      # local time steps: NumPy arithmetic
            return super().rk4(dt)
        Q = np.ascontiguousarray(self.claw.Q, dtype=float)
        F = self.riemann_solver.solve_F
        k1 = F(Q)
        k2 = F(axpy_kernel(Q, dt / 2, k1))
        k3 = F(axpy_kernel(Q, dt / 2, k2))
        k4 = F(axpy_kernel(Q, dt, k3))
        self.claw.Q = rk4_final_kernel(Q, dt / 6, k1, k2, k3, k4)
