"""Run the Section 5.2 simulations and store the raw results in ./data.

    python post_processing_utilities/part2/run.py            # everything, in parallel
    python post_processing_utilities/part2/run.py ts2_T17    # only jobs whose name starts so
    python post_processing_utilities/part2/run.py --resume   # only jobs without stored results

The TS1 studies run once per Riemann solver. Then run fine.py (extra fine grids) and
make_report.py (figures and tables).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMBA_NUM_THREADS"):          # the jobs already run one per process
    os.environ.setdefault(_v, "1")

import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import cases
from convergence import convergence_study

DATA = Path(__file__).resolve().parent / "data"
TOL = 1e-10


def save(name, obj):
    DATA.mkdir(exist_ok=True)
    with open(DATA / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh)


def integrate(claw, solver, times):
    stepper = cases.stepper_for(claw, solver)
    with tempfile.TemporaryDirectory() as tmp:
        stepper.run(T_end=times[-1], output_times=times, output_dir=Path(tmp))
        d = np.load(Path(tmp) / "solution.npz")
        return d["t"], d["Q"]


def ts1(name, solver):
    folder, script, levels, T, rate, names = cases.TS1[name]
    mod = cases.ts1_module(name)
    with tempfile.TemporaryDirectory() as tmp:
        res = convergence_study(cases.ts1_builder(name, flux=solver), mod.exact, T, levels, name=name,
                                out_dir=tmp, dt_over_h=None if rate is None else rate(mod),
                                var_names=names, plot=False)
    save(f"ts1_{name}_{solver}", res)


def t8_snapshots():
    build = cases.ts1_builder("T8")
    out = {}
    for n in (100, 400, 1600):
        st = build(n)
        dt = 0.4 * st.claw.mesh.cell_widths.min()
        st.compute_minimum_dt = lambda dt=dt: dt
        with tempfile.TemporaryDirectory() as tmp:
            st.run(T_end=1.0, output_times=[0.4, 0.8, 1.0], output_dir=Path(tmp))
            d = np.load(Path(tmp) / "solution.npz")
            out[n] = dict(x=st.claw.cell_centers[0], t=d["t"], Q=d["Q"])
    save("snap_T8", out)


def ts2(name, n):
    build, levels, times, (label, J) = cases.TS2[name]
    claw, solver = build(n)
    start = time.perf_counter()
    t, Q = integrate(claw, solver, times)
    wall = time.perf_counter() - start
    values = []
    for q in Q:
        claw.Q = q
        values.append(J(claw))
    mesh = claw.mesh
    save(f"ts2_{name}_{n:05d}", dict(n=n, t=t, Q=Q, J=np.array(values), x=mesh.cell_centers,
                                     V=mesh.cell_volumes, h=claw.h if name == "T11" else None,
                                     wall=wall))


def lake(n):
    claw, solver = cases.t11(n, eps=0.0)
    t, Q = integrate(claw, solver, [0.05, 0.1, 0.15, 0.2])
    V = claw.cell_volumes
    v = Q[-1, 1] / Q[-1, 0]
    eta = Q[-1, 0] / claw.grav - claw.h
    save(f"lake_{n:05d}", dict(n=n, h=2.0 / n, x=claw.cell_centers[0], v=v, eta=eta,
                               bed=claw.h, vinf=np.abs(v).max(),
                               v1=float(np.sum(np.abs(v) * V) / V.sum()),
                               v2=float(np.sqrt(np.sum(v ** 2 * V) / V.sum())),
                               etainf=np.abs(eta - 1.0).max()))


def nozzle(n, mu, local, stretched):
    """March to steady state; stop when the residual has dropped by TOL."""
    claw, solver = cases.t13(n, mu, stretched)
    stepper = cases.stepper_for(claw, solver)
    mesh = claw.mesh
    V, dx = mesh.cell_volumes, mesh.cell_widths[0]
    history, converged = [], False
    start = time.perf_counter()
    for it in range(2_000_000):
        R = solver.solve_F(claw.Q)
        r = np.sqrt(np.sum(R ** 2 * V))
        history.append(r)
        if not np.isfinite(r):
            break
        if r < TOL * history[0]:
            converged = True
            break
        if local:                                 # cell-wise dt_i = cfl dx_i / S_i
            S = np.max([claw.max_wave_speed(mesh.face_normals[:, f], claw.Q) for f in (0, 1)], axis=0)
            dt = cases.CFL * dx / S
        else:
            dt = stepper.compute_minimum_dt()
        stepper.advance_time_step(dt)
    save(f"nozzle_n{n:04d}_mu{mu:.1f}_{'local' if local else 'global'}_"
         f"{'stretched' if stretched else 'uniform'}",
         dict(n=n, mu=mu, local=local, stretched=stretched, converged=converged, its=it,
              res=np.array(history) / history[0], x=mesh.cell_centers[0], dx=dx, A=claw.A,
              Q=claw.Q, wall=time.perf_counter() - start))


def jobs():
    """(name, cost estimate, function, args); the expensive ones are started first."""
    out = [(f"ts1_{k}_{s}", {"T16": 900, "T4": 300, "T3": 200}.get(k, 30), ts1, (k, s))
           for k in cases.TS1 for s in cases.SOLVERS]
    out.append(("snap_T8", 5, t8_snapshots, ()))
    for name, (_, levels, _, _) in cases.TS2.items():
        dim = 1 if name in ("T11", "T15") else 2
        for n in levels:
            cost = (n / levels[-1]) ** (dim + 1) * {"T19": 8000, "T18": 1500, "T17": 700,
                                                    "T5": 300, "T12": 300}.get(name, 30)
            out.append((f"ts2_{name}_{n}", cost, ts2, (name, n)))
    for n in (50, 100, 200, 400, 800, 1600, 3200):
        out.append((f"lake_{n}", n / 100, lake, (n,)))
    for mu in cases.MUS:
        for n in cases.NOZZLE_LEVELS:
            out.append((f"nozzle_{n}_{mu}_local_uniform", n, nozzle, (n, mu, True, False)))
        out.append((f"nozzle_200_{mu}_global_uniform", 100, nozzle, (200, mu, False, False)))
        out.append((f"nozzle_200_{mu}_local_stretched", 200, nozzle, (200, mu, True, True)))
        out.append((f"nozzle_200_{mu}_global_stretched", 1000, nozzle, (200, mu, False, True)))
    return sorted(out, key=lambda j: -j[1])


def result_file(name):
    """The file a job writes when it finishes."""
    p = name.split("_")
    if p[0] == "ts2":
        name = f"ts2_{p[1]}_{int(p[2]):05d}"
    elif p[0] == "lake":
        name = f"lake_{int(p[1]):05d}"
    elif p[0] == "nozzle":
        name = f"nozzle_n{int(p[1]):04d}_mu{p[2]}_{p[3]}_{p[4]}"
    return DATA / f"{name}.pkl"


def main():
    args = [a for a in sys.argv[1:] if a != "--resume"]
    selected = [j for j in jobs() if not args or any(j[0].startswith(a) for a in args)]
    if "--resume" in sys.argv:                    # skip jobs whose results are already on disk
        selected = [j for j in selected if not result_file(j[0]).exists()]
    if not selected:
        print("nothing to run")
        return False
    workers = min(len(selected), max(1, (os.cpu_count() or 2) // 2))
    print(f"{len(selected)} jobs on {workers} processes", flush=True)
    failed, t0 = [], time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(f, *a): name for name, _, f, a in selected}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                fut.result()
                print(f"done   {name}  ({time.perf_counter() - t0:.0f} s)", flush=True)
            except Exception as exc:                          # report and keep going
                failed.append(name)
                print(f"FAILED {name}: {exc!r}", flush=True)
    print(f"finished in {time.perf_counter() - t0:.0f} s; failed: {failed or 'none'}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
