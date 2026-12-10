"""Extra fine grids for T16 (isentropic vortex), which is still pre-asymptotic at 320 x 224.

    python post_processing_utilities/part2/t16_fine.py

AI USAGE DISCLOSURE: written by an AI coding assistant (Claude, via Claude Code, by
Anthropic). The method is the one in CLAW.py / RiemannSolvers.py / TimeStepping.py (first
order, HLL, RK4, fixed dt/h), re-implemented with numba for a periodic uniform grid only,
because the NumPy loop is too slow beyond 320 x 224. Before any fine grid is run, the
kernel is compared with the stored NumPy solutions at 160 and 320; it stops if they differ.
"""
import pickle
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

import cases
from convergence import error_norms, exact_cell_averages, mesh_size
from mesh import build_uniform_cartesian_mesh

DATA = Path(__file__).resolve().parent / "data"
GAMMA = 1.4
FINE = [640, 1280, 2560]


@njit(inline="always")
def face_flux(rl, unl, utl, el, rr, unr, utr, er):
    """HLL flux through a face; (r, rho u_normal, rho u_tangential, rho E) on both sides."""
    vl, vr = unl / rl, unr / rr
    pl = (GAMMA - 1.0) * (el - 0.5 * (unl * unl + utl * utl) / rl)
    pr = (GAMMA - 1.0) * (er - 0.5 * (unr * unr + utr * utr) / rr)
    cl, cr = np.sqrt(GAMMA * pl / rl), np.sqrt(GAMMA * pr / rr)
    s1, s2 = min(vl - cl, vr - cr), max(vl + cl, vr + cr)
    fl0, fl1, fl2, fl3 = unl, unl * vl + pl, utl * vl, (el + pl) * vl
    fr0, fr1, fr2, fr3 = unr, unr * vr + pr, utr * vr, (er + pr) * vr
    if s1 >= 0.0:
        return fl0, fl1, fl2, fl3
    if s2 <= 0.0:
        return fr0, fr1, fr2, fr3
    d = 1.0 / (s2 - s1)
    return ((s2 * fl0 - s1 * fr0 + s1 * s2 * (rr - rl)) * d,
            (s2 * fl1 - s1 * fr1 + s1 * s2 * (unr - unl)) * d,
            (s2 * fl2 - s1 * fr2 + s1 * s2 * (utr - utl)) * d,
            (s2 * fl3 - s1 * fr3 + s1 * s2 * (er - el)) * d)


@njit(parallel=True)
def rhs(Q, hx, hy, out):
    """Q, out: (4, ny, nx), periodic in both directions."""
    _, ny, nx = Q.shape
    for j in prange(ny):
        jm, jp = (j - 1) % ny, (j + 1) % ny
        for i in range(nx):
            im, ip = (i - 1) % nx, (i + 1) % nx
            r, mx, my, e = Q[0, j, i], Q[1, j, i], Q[2, j, i], Q[3, j, i]
            a = face_flux(r, mx, my, e, Q[0, j, ip], Q[1, j, ip], Q[2, j, ip], Q[3, j, ip])
            b = face_flux(Q[0, j, im], Q[1, j, im], Q[2, j, im], Q[3, j, im], r, mx, my, e)
            c = face_flux(r, my, mx, e, Q[0, jp, i], Q[2, jp, i], Q[1, jp, i], Q[3, jp, i])
            d = face_flux(Q[0, jm, i], Q[2, jm, i], Q[1, jm, i], Q[3, jm, i], r, my, mx, e)
            out[0, j, i] = -(a[0] - b[0]) / hx - (c[0] - d[0]) / hy
            out[1, j, i] = -(a[1] - b[1]) / hx - (c[2] - d[2]) / hy
            out[2, j, i] = -(a[2] - b[2]) / hx - (c[1] - d[1]) / hy
            out[3, j, i] = -(a[3] - b[3]) / hx - (c[3] - d[3]) / hy


@njit(parallel=True)
def combine(out, Q, a, K):
    """out = Q + a K."""
    for j in prange(Q.shape[1]):
        out[:, j] = Q[:, j] + a * K[:, j]


@njit(parallel=True)
def accumulate(Q, dt, k1, k2, k3, k4):
    for j in prange(Q.shape[1]):
        Q[:, j] += dt / 6.0 * (k1[:, j] + 2.0 * k2[:, j] + 2.0 * k3[:, j] + k4[:, j])


def solve(n):
    mod = cases.ts1_module("T16")
    T = cases.TS1["T16"][3]
    mesh = build_uniform_cartesian_mesh([0.0, 0.0], [mod.LX, mod.LY], [n, int(round(0.7 * n))],
                                        periodic=True)
    nx, ny = mesh.grid_shape
    hx, hy = mod.LX / nx, mod.LY / ny
    x1, x2 = mesh.cell_centers
    Q = np.array(mod.exact(0.0, x1, x2)).reshape(4, ny, nx)      # cell-centre initial data
    k1, k2, k3, k4, S = (np.empty_like(Q) for _ in range(5))
    dt_fixed = mod.DT_OVER_H * float(mesh.cell_widths.min())
    t = 0.0
    while t < T:
        dt = min(dt_fixed, T - t)
        rhs(Q, hx, hy, k1)
        combine(S, Q, 0.5 * dt, k1)
        rhs(S, hx, hy, k2)
        combine(S, Q, 0.5 * dt, k2)
        rhs(S, hx, hy, k3)
        combine(S, Q, dt, k3)
        rhs(S, hx, hy, k4)
        accumulate(Q, dt, k1, k2, k3, k4)
        t = T if dt >= T - t else t + dt
    return mesh, Q.reshape(4, -1), T


def main():
    with open(DATA / "ts1_T16.pkl", "rb") as fh:
        stored = pickle.load(fh)
    for n in (160, 320):
        _, Q, _ = solve(n)
        ref = stored["Q"][stored["n"].index(n)]
        diff = np.abs(Q - ref).max()
        change = np.abs(ref - stored["Q_exact"][stored["n"].index(n)]).max()
        print(f"n = {n}: max |numba - numpy| = {diff:.3e}  (max error of solution {change:.3e})",
              flush=True)
        assert diff < 1e-10, "the kernel does not reproduce the NumPy solver"

    mod = cases.ts1_module("T16")
    out = dict(n=[], h=[], errors={k: [] for k in ("L1", "L2", "Linf")}, check_max_diff=diff)
    for n in FINE:
        start = time.perf_counter()
        mesh, Q, T = solve(n)
        errs = error_norms(Q, exact_cell_averages(mod.exact, T, mesh, 4, 3), mesh.cell_volumes)
        out["n"].append(n)
        out["h"].append(mesh_size(mesh))
        for k in errs:
            out["errors"][k].append(errs[k])
        with open(DATA / "t16_fine.pkl", "wb") as fh:          # saved after every level
            pickle.dump(out, fh)
        print(f"n = {n}: L1 = {errs['L1']}  ({time.perf_counter() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
