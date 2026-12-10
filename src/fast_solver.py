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
    SWE: {"in": 1, "out": 2, "wall": 3, "flather": 4},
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
                bn = 0.0
                for k in range(d):
                    n[k] = normals[k, f, c]
                    if kind == 0:
                        bn += beta[k, c] * n[k]
                hl = vols[c] / areas[f, c]
                j = nb[f, c]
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
        kinds = ((LinearAdvectionDiffusion, LIN), (Burgers, BURG), (ShallowWater, SWE))
        kind = next((k for cls, k in kinds if isinstance(claw, cls)), None)
        scheme = {"rusanov": RUSANOV, "hll": HLL}.get(self.type)
        if kind is None or scheme is None:
            return                                    # unsupported claw / flux: NumPy path
        if self.p == 2 and (self.slope_method != "minmod" or mesh.element_type != "hcube"):
            return                                    # numba second order: minmod on Cartesian meshes only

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
        self._fast_args["viscous"] = bool(np.any(self._fast_args["nu"] != 0.0))
        self._fast_kind = kind
        self._fast_h = np.ascontiguousarray(mesh.cell_widths.min(axis=0))
        self._fast = True

    # optional constant (m, ncells) array subtracted from every right-hand side, e.g. the rhs of a
    # rest state for a well-balanced perturbation scheme; applied in the same parallel pass as the source
    rhs_offset = None

    def solve_F(self, Q):
        if not self._fast:
            rhs = super().solve_F(Q)
            return rhs if self.rhs_offset is None else rhs - self.rhs_offset
        Q = np.ascontiguousarray(Q, dtype=float)
        sig = None
        if self.p == 2:
            a = self._fast_args
            ref = self.recon_ref if self.recon_ref is not None else self._zero_ref(Q)
            sig = slope_kernel(Q, ref, a["nb"], a["normals"], a["areas"], a["vols"], self._fast_kind)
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

    # Runge-Kutta stages as parallel numba loops (same arithmetic as TimeStepper, no NumPy temporaries)
    def explicit_euler(self, dt):
        Q = np.ascontiguousarray(self.claw.Q, dtype=float)
        self.claw.Q = axpy_kernel(Q, dt, self.riemann_solver.solve_F(Q))

    def rk3(self, dt):
        Q = np.ascontiguousarray(self.claw.Q, dtype=float)
        F = self.riemann_solver.solve_F
        k1 = F(Q)
        k2 = F(axpy_kernel(Q, dt / 2, k1))
        k3 = F(rk3_stage2_kernel(Q, dt, k1, k2))
        self.claw.Q = rk3_final_kernel(Q, dt / 6, k1, k2, k3)

    def rk4(self, dt):
        Q = np.ascontiguousarray(self.claw.Q, dtype=float)
        F = self.riemann_solver.solve_F
        k1 = F(Q)
        k2 = F(axpy_kernel(Q, dt / 2, k1))
        k3 = F(axpy_kernel(Q, dt / 2, k2))
        k4 = F(axpy_kernel(Q, dt, k3))
        self.claw.Q = rk4_final_kernel(Q, dt / 6, k1, k2, k3, k4)
