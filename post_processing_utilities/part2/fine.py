"""Extra fine grids, with compiled code: T16 (isentropic vortex, still pre-asymptotic at 320 x 224)
with each Riemann solver, and the TS2 cases that do not reach the 1% criterion (T5, T11, T12).

    python post_processing_utilities/part2/fine.py            # only the grids without results
    python post_processing_utilities/part2/fine.py --fresh    # all of them (hours)

Run after run.py: every case is first compared with a stored solution, and the script stops if
they differ. T16 has its own kernel (periodic uniform grid only, about 6 times faster than the
general one of src/fast_solver.py); the TS2 cases use fast_solver.py.

AI USAGE DISCLOSURE: written by an AI coding assistant (Claude, via Claude Code, by Anthropic).
"""
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

import cases
from convergence import error_norms, exact_cell_averages, mesh_size
from mesh import build_uniform_cartesian_mesh

DATA = Path(__file__).resolve().parent / "data"
GAMMA = 1.4
T16_FINE = [640, 1280, 2560]
CHECK = {"T5": 200, "T11": 1600, "T12": 200}
TS2_FINE = {"T11": [6400, 12800, 25600, 51200, 102400], "T5": [800, 1600], "T12": [800, 1600]}


# ====================================================================
# T16
# ====================================================================
@njit(inline="always")
def face_flux(rl, unl, utl, el, rr, unr, utr, er, rusanov):
    """HLL or Rusanov flux through a face; (r, rho u_normal, rho u_tangential, rho E) on both sides."""
    vl, vr = unl / rl, unr / rr
    pl = (GAMMA - 1.0) * (el - 0.5 * (unl * unl + utl * utl) / rl)
    pr = (GAMMA - 1.0) * (er - 0.5 * (unr * unr + utr * utr) / rr)
    cl, cr = np.sqrt(GAMMA * pl / rl), np.sqrt(GAMMA * pr / rr)
    s1, s2 = min(vl - cl, vr - cr), max(vl + cl, vr + cr)
    fl0, fl1, fl2, fl3 = unl, unl * vl + pl, utl * vl, (el + pl) * vl
    fr0, fr1, fr2, fr3 = unr, unr * vr + pr, utr * vr, (er + pr) * vr
    if rusanov:
        s = 0.5 * max(abs(vl - cl), abs(vl + cl), abs(vr - cr), abs(vr + cr))
        return (0.5 * (fl0 + fr0) - s * (rr - rl), 0.5 * (fl1 + fr1) - s * (unr - unl),
                0.5 * (fl2 + fr2) - s * (utr - utl), 0.5 * (fl3 + fr3) - s * (er - el))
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
def rhs(Q, hx, hy, out, rusanov):
    """Q, out: (4, ny, nx), periodic in both directions."""
    _, ny, nx = Q.shape
    for j in prange(ny):
        jm, jp = (j - 1) % ny, (j + 1) % ny
        for i in range(nx):
            im, ip = (i - 1) % nx, (i + 1) % nx
            r, mx, my, e = Q[0, j, i], Q[1, j, i], Q[2, j, i], Q[3, j, i]
            a = face_flux(r, mx, my, e, Q[0, j, ip], Q[1, j, ip], Q[2, j, ip], Q[3, j, ip], rusanov)
            b = face_flux(Q[0, j, im], Q[1, j, im], Q[2, j, im], Q[3, j, im], r, mx, my, e, rusanov)
            c = face_flux(r, my, mx, e, Q[0, jp, i], Q[2, jp, i], Q[1, jp, i], Q[3, jp, i], rusanov)
            d = face_flux(Q[0, jm, i], Q[2, jm, i], Q[1, jm, i], Q[3, jm, i], r, my, mx, e, rusanov)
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


def solve_t16(n, solver):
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
    t, rusanov = 0.0, solver == "rusanov"
    while t < T:
        dt = min(dt_fixed, T - t)
        rhs(Q, hx, hy, k1, rusanov)
        combine(S, Q, 0.5 * dt, k1)
        rhs(S, hx, hy, k2, rusanov)
        combine(S, Q, 0.5 * dt, k2)
        rhs(S, hx, hy, k3, rusanov)
        combine(S, Q, dt, k3)
        rhs(S, hx, hy, k4, rusanov)
        accumulate(Q, dt, k1, k2, k3, k4)
        t = T if dt >= T - t else t + dt
    return mesh, Q.reshape(4, -1), T


def t16(solver, fresh):
    path = DATA / f"t16_fine_{solver}.pkl"
    if not fresh and path.exists():
        with open(path, "rb") as fh:
            if set(T16_FINE) <= set(pickle.load(fh)["n"]):
                return
    with open(DATA / f"ts1_T16_{solver}.pkl", "rb") as fh:
        stored = pickle.load(fh)
    for n in (160, 320):
        _, Q, _ = solve_t16(n, solver)
        ref = stored["Q"][stored["n"].index(n)]
        diff = np.abs(Q - ref).max()
        print(f"T16 {solver} n = {n}: max |kernel - stored| = {diff:.3e}", flush=True)
        assert diff < 1e-10, "the kernel does not reproduce the solver"

    mod = cases.ts1_module("T16")
    out = dict(n=[], h=[], errors={k: [] for k in ("L1", "L2", "Linf")}, check_max_diff=diff)
    for n in T16_FINE:
        start = time.perf_counter()
        mesh, Q, T = solve_t16(n, solver)
        errs = error_norms(Q, exact_cell_averages(mod.exact, T, mesh, 4, 3), mesh.cell_volumes)
        out["n"].append(n)
        out["h"].append(mesh_size(mesh))
        for k in errs:
            out["errors"][k].append(errs[k])
        with open(path, "wb") as fh:                          # saved after every level
            pickle.dump(out, fh)
        print(f"T16 {solver} n = {n}: L1 = {errs['L1']}  ({time.perf_counter() - start:.0f} s)",
              flush=True)


# ====================================================================
# TS2
# ====================================================================
def solve_ts2(name, n):
    build, _, times, (_, J) = cases.TS2[name]
    claw, solver = build(n)
    stepper = cases.stepper_for(claw, solver)
    if name == "T5":                                  # time-independent wave speeds
        dt = stepper.compute_minimum_dt()
        stepper.compute_minimum_dt = lambda: dt
    stepper.write_to_output = lambda *a, **k: None    # keep only what is stored below
    values, seen = [], []

    # TimeStepper.run with the integrated output recorded at each snapshot
    t = 0.0
    pending = list(times)
    start = time.perf_counter()
    while pending:
        dt = stepper.compute_minimum_dt()
        hit = pending[0] - t <= dt
        if hit:
            dt = pending[0] - t
        stepper.advance_time_step(dt)
        if hit:
            t = pending.pop(0)
            values.append(J(claw))
            seen.append(t)
        else:
            t += dt
    mesh = claw.mesh
    return dict(n=n, t=np.array([0.0] + seen), J=np.array([np.nan] + values),
                Q=claw.Q[None, :1].copy(), x=mesh.cell_centers, V=mesh.cell_volumes,
                wall=time.perf_counter() - start)


def ts2(fresh):
    todo = {name: [n for n in levels
                   if fresh or not (DATA / f"ts2fine_{name}_{n:06d}.pkl").exists()]
            for name, levels in TS2_FINE.items()}
    for name, n in CHECK.items():
        if not todo[name]:
            continue
        with open(DATA / f"ts2_{name}_{n:05d}.pkl", "rb") as fh:
            ref = pickle.load(fh)
        new = solve_ts2(name, n)
        diff = np.abs(new["Q"][-1, 0] - ref["Q"][-1, 0]).max() / np.abs(ref["Q"][-1, 0]).max()
        print(f"{name} n = {n}: relative max |new - stored| = {diff:.3e}, "
              f"J = {new['J'][-1]:.10g} vs {ref['J'][-1]:.10g}", flush=True)
        assert diff < 1e-10, "the stored solution is not reproduced"
    for name, levels in todo.items():
        for n in levels:
            r = solve_ts2(name, n)
            with open(DATA / f"ts2fine_{name}_{n:06d}.pkl", "wb") as fh:
                pickle.dump(r, fh)
            print(f"{name} n = {n}: J = {r['J'][-1]:.8g}  ({r['wall']:.0f} s)", flush=True)



def main():
    fresh = "--fresh" in sys.argv
    ts2(fresh)
    for solver in cases.SOLVERS:
        t16(solver, fresh)


if __name__ == "__main__":
    main()
