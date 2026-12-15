"""Study-only acceleration of Cartesian p=2/minmod inviscid fluxes.

Mirrors src/Reconstruct.py, RiemannSolvers.py and TimeStepping.py. The study
checks RHS and RK4 results against those implementations before running.
No positivity fallback, reference-state reconstruction, or fastmath is used.
Supported laws: scalar advection (0), shallow water (1), Euler (2).
Boundary codes: outflow (0), prescribed inflow (1), pressure-only wall (2).
"""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def pressure(q, kind, gamma):
    if kind == 1:
        return 0.5 * q[0] ** 2
    kinetic = 0.0
    for v in range(1, q.size - 1):
        kinetic += q[v] ** 2 / max(q[0], 1e-12)
    return (gamma - 1.0) * (q[-1] - 0.5 * kinetic)


@njit(cache=True)
def physical(q, axis, sign, kind, gamma, beta, flux):
    if kind == 0:
        flux[0] = q[0] * beta * sign
        return beta * sign, 0.0
    p = pressure(q, kind, gamma)
    vn = q[axis + 1] / max(q[0], 1e-12) * sign
    flux[0] = q[axis + 1] * sign
    last_mom = q.size if kind == 1 else q.size - 1
    for v in range(1, last_mom):
        flux[v] = q[v] * vn
    flux[axis + 1] += p * sign
    if kind == 2:
        flux[-1] = (q[-1] + p) * vn
    sound = np.sqrt(max(q[0], 0.0)) if kind == 1 else np.sqrt(
        max(gamma * p / max(q[0], 1e-12), 0.0))
    return vn, sound


@njit(parallel=True)
def rhs(Q, nb, widths, beta, source, codes, inflow, kind, hll, gamma):
    m, nc = Q.shape
    dim = widths.shape[0]
    # Half-cell increments rather than dimensional gradients.
    delta = np.zeros((dim, m, nc))
    for axis in range(dim):
        for c in prange(nc):
            left, right = nb[axis, c], nb[axis + dim, c]
            if left < 0 or right < 0:
                continue
            dl = 0.5 * (widths[axis, c] + widths[axis, left])
            dr = 0.5 * (widths[axis, c] + widths[axis, right])
            for v in range(m):
                a = (Q[v, c] - Q[v, left]) / dl
                b = (Q[v, right] - Q[v, c]) / dr
                if a * b > 0.0:
                    slope = a if abs(a) < abs(b) else b
                    delta[axis, v, c] = 0.5 * widths[axis, c] * slope
    out = np.zeros_like(Q)
    nchunks = 32
    chunk = (nc + nchunks - 1) // nchunks
    for block in prange(nchunks):
        ql, qr, fl, fr = np.empty(m), np.empty(m), np.empty(m), np.empty(m)
        for c in range(block * chunk, min(nc, (block + 1) * chunk)):
            for f in range(2 * dim):
                axis = f % dim
                sign = -1.0 if f < dim else 1.0
                j = nb[f, c]
                if j >= 0:
                    for v in range(m):
                        ql[v] = Q[v, c] + sign * delta[axis, v, c]
                        qr[v] = Q[v, j] - sign * delta[axis, v, j]
                    bface = 0.5 * (beta[axis, c] + beta[axis, j])
                    vl, cl = physical(ql, axis, sign, kind, gamma, bface, fl)
                    vr, cr = physical(qr, axis, sign, kind, gamma, bface, fr)
                    s1, s2 = min(vl - cl, vr - cr), max(vl + cl, vr + cr)
                    speed = max(abs(vl) + cl, abs(vr) + cr)
                    for v in range(m):
                        if hll:
                            if s1 >= 0.0:
                                flux = fl[v]
                            elif s2 <= 0.0:
                                flux = fr[v]
                            else:
                                flux = (s2 * fl[v] - s1 * fr[v]
                                        + s1 * s2 * (qr[v] - ql[v])) / (s2 - s1)
                        else:
                            flux = 0.5 * (fl[v] + fr[v] - speed * (qr[v] - ql[v]))
                        out[v, c] -= flux / widths[axis, c]
                else:
                    code = codes[f, c]
                    for v in range(m):
                        ql[v] = inflow[v] if code == 1 else Q[v, c]
                    if code == 2:
                        out[axis + 1, c] -= pressure(ql, kind, gamma) * sign / widths[axis, c]
                    else:
                        physical(ql, axis, sign, kind, gamma, beta[axis, c], fl)
                        for v in range(m):
                            out[v, c] -= fl[v] / widths[axis, c]
            for axis in range(dim):
                if kind == 1:
                    out[axis + 1, c] += Q[0, c] * source[axis, c]
    return out


@njit(cache=True)
def timestep(Q, widths, beta, kind, gamma, cfl):
    max_rate = 0.0
    for c in range(Q.shape[1]):
        rate = 0.0
        if kind == 0:
            for axis in range(widths.shape[0]):
                rate += abs(beta[axis, c]) / widths[axis, c]
        else:
            if kind == 1:
                sound = np.sqrt(max(Q[0, c], 0.0))
            else:
                p = pressure(Q[:, c], kind, gamma)
                sound = np.sqrt(max(gamma * p / max(Q[0, c], 1e-12), 0.0))
            for axis in range(widths.shape[0]):
                rate += (abs(Q[axis + 1, c] / max(Q[0, c], 1e-12)) + sound) / widths[axis, c]
        max_rate = max(max_rate, rate)
    return cfl / max(max_rate, 1e-14)


@njit
def rk4(Q, dt, args):
    k1 = rhs(Q, *args)
    k2 = rhs(Q + 0.5 * dt * k1, *args)
    k3 = rhs(Q + 0.5 * dt * k2, *args)
    k4 = rhs(Q + dt * k3, *args)
    return Q + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@njit
def advance(Q, t, target, args, cfl, max_steps=100):
    """Bounded batches permit progress logging and finite-state checks."""
    steps = 0
    while t < target and steps < max_steps:
        dt = timestep(Q, args[1], args[2], args[6], args[8], cfl)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("Invalid timestep")
        dt = min(dt, target - t)
        Q = rk4(Q, dt, args)
        t = target if dt >= target - t else t + dt
        steps += 1
    return Q, t, steps
