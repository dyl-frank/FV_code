"""Extra fine grids for the TS2 cases that do not reach the 1% criterion: T5, T11, T12.

    python post_processing_utilities/part2/ts2_fine.py

AI USAGE DISCLOSURE: written by an AI coding assistant (Claude, via Claude Code, by
Anthropic). Uses src/fast_solver.py for the fluxes. The time step is eq. (73), as in
TimeStepping.py (FastTimeStepper uses a different 2D rule, so it is not used). Each case is
first compared with a stored NumPy solution; the script stops if they differ.
"""
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

import cases
from fast_solver import FastRiemannSolver
from TimeStepping import TimeStepper

DATA = Path(__file__).resolve().parent / "data"
CHECK = {"T5": 200, "T11": 1600, "T12": 200}
FINE = {"T11": [6400, 12800, 25600, 51200, 102400], "T5": [800, 1600], "T12": [800, 1600]}


@njit(parallel=True)
def swe_rate(Q, h):
    """max over cells of sum_k (|v_k| + c) / dx_k; Q (1 + d, ncells), h (d, ncells)."""
    ncells = Q.shape[1]
    rate = np.empty(ncells)
    for c in prange(ncells):
        a = np.sqrt(Q[0, c])
        r = 0.0
        for k in range(h.shape[0]):
            r += (abs(Q[1 + k, c] / Q[0, c]) + a) / h[k, c]
        rate[c] = r
    return rate.max()


def solve(name, n):
    build, _, times, (_, J) = cases.TS2[name]
    claw, numpy_solver = build(n)
    solver = FastRiemannSolver(claw, type=numpy_solver.type, bc=numpy_solver.bc)
    assert solver._fast
    stepper = TimeStepper(claw, solver, type="rk4", cfl=cases.CFL)
    if name == "T5":                                  # time-independent wave speeds
        dt = stepper.compute_minimum_dt()
        stepper.compute_minimum_dt = lambda: dt
    else:
        widths = np.ascontiguousarray(claw.mesh.cell_widths)
        reference = stepper.compute_minimum_dt()
        stepper.compute_minimum_dt = lambda: cases.CFL / swe_rate(claw.Q, widths)
        assert abs(stepper.compute_minimum_dt() / reference - 1.0) < 1e-12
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


def main():
    for name, n in CHECK.items():
        with open(DATA / f"ts2_{name}_{n:05d}.pkl", "rb") as fh:
            ref = pickle.load(fh)
        new = solve(name, n)
        diff = np.abs(new["Q"][-1, 0] - ref["Q"][-1, 0]).max() / np.abs(ref["Q"][-1, 0]).max()
        print(f"{name} n = {n}: relative max |numba - numpy| = {diff:.3e}, "
              f"J = {new['J'][-1]:.10g} vs {ref['J'][-1]:.10g}", flush=True)
        assert diff < 1e-10, "the fast path does not reproduce the NumPy solver"
    for name, levels in FINE.items():
        for n in levels:
            r = solve(name, n)
            with open(DATA / f"ts2fine_{name}_{n:06d}.pkl", "wb") as fh:
                pickle.dump(r, fh)
            print(f"{name} n = {n}: J = {r['J'][-1]:.8g}  ({r['wall']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
