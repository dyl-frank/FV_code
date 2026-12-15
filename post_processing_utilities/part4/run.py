"""Run the Section 5.4 (Part 4) simulations and store the raw results in ./data.

    python post_processing_utilities/part4/run.py            # everything, in parallel
    python post_processing_utilities/part4/run.py t21        # only jobs whose name starts so
    python post_processing_utilities/part4/run.py --resume   # only jobs without stored results

Jobs (all first order, HLL, on the provided cfdedu meshes):
    t20_M<mach>_n<nref>   NACA 0012, M = 0.5 and 0.85, nref 0..5, marched to steady state
                          (extension/airfoil/airfoil_model.py: characteristic far field, local
                          time stepping, RK4 stages, residual drop 1e-6)
    t21_n<nref>           pentagon explosion, nref 0..7, T = 1.5, snapshots at kT/8
    t22_n<nref>           ND-logo explosion, nref 0..2, T = 0.3, snapshots at kT/8
    t4_snapshot           T4 on a jittered triangle mesh (n = 40) at t = T, for the snapshot figure
The TS1 unstructured convergence studies are run by tests/P3.*/P3.*UnstructConverg.py.

Then build the figures and tables with make_report.py.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "base/mesh_generation", "extension/airfoil", "post_processing_utilities"):
    sys.path.insert(0, str(ROOT / p))
from CLAW import Euler, LinearAdvectionDiffusion
from convert_cfdedu_mesh import read_cfdedu_simplex_mesh
from mesh import build_triangulated_box_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper
from convergence import periodic_wrap

DATA = Path(__file__).resolve().parent / "data"
MESHES = ROOT / "cfdedu_py" / "mesh" / "meshes"
GAMMA = 1.4
CFL = 0.4

# T21 / T22 initial conditions (spec eqs. 68-70): (rho, P) = (1, 1) inside D, (0.125, 0.1) outside
T21 = dict(mesh="regpoly0cfg2", nrefs=range(8), T=1.5, centers=[(0.3, 0.3)], radius=0.2)
T22 = dict(mesh="nd0", nrefs=range(3), T=0.3,
           centers=[(0.922, -0.445), (0.361, -0.179), (0.681, -0.656)], radius=0.04)
T20_MACHS = (0.5, 0.85)
T20_NREFS = range(6)


def save(name, obj):
    DATA.mkdir(exist_ok=True)
    with open(DATA / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh)


def load_mesh(name, nref):
    return read_cfdedu_simplex_mesh(MESHES / f"{name}-simp-nref{nref}p1.mat")


def totals(claw, Q):
    """Total mass, energy and kinetic energy (integrals over the domain)."""
    V = claw.mesh.cell_volumes
    ke = 0.5 * (Q[1] ** 2 + Q[2] ** 2) / Q[0]
    return dict(mass=float(Q[0] @ V), energy=float(Q[3] @ V), kinetic=float(ke @ V))


def explosion(case, nref):
    mesh = load_mesh(case["mesh"], nref)
    claw = Euler(mesh, gamma=GAMMA)

    def ic(x1, x2):
        inside = np.zeros_like(x1, dtype=bool)
        for c1, c2 in case["centers"]:
            inside |= (x1 - c1) ** 2 + (x2 - c2) ** 2 <= case["radius"] ** 2
        return claw.to_conservative(np.where(inside, 1.0, 0.125), np.zeros((2, x1.size)),
                                    np.where(inside, 1.0, 0.1))

    claw.set_initial_condition(ic)
    labels = np.unique(mesh.boundary_labels[mesh.neighbor_cell < 0])
    solver = RiemannSolver(claw, type="hll", bc={int(k): ("slipwall", None) for k in labels})
    times = [k * case["T"] / 8 for k in range(1, 9)]
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        TimeStepper(claw, solver, type="rk4", cfl=CFL).run(T_end=case["T"], output_times=times,
                                                           output_dir=Path(tmp))
        with np.load(Path(tmp) / "solution.npz") as d:          # closed before tmp is removed
            t, Q = d["t"], d["Q"]
    return dict(nref=nref, ncells=mesh.ncells, t=t, Q=Q, seconds=time.time() - t0,
                totals=[totals(claw, q) for q in Q],
                node_coords=mesh.node_coords, cell_nodes=mesh.cell_nodes,
                cell_volumes=mesh.cell_volumes, h=float(np.sqrt(mesh.cell_volumes.mean())))


def t20(mach, nref):
    import airfoil_model as model
    out, claw = model.run_case(mach, GAMMA, 0.12, nref=nref, tol=1e-6, max_iter=100000)
    mesh = claw.mesh
    return dict(mach=mach, nref=nref, ncells=mesh.ncells, Q=claw.Q.copy(), **out,
                node_coords=mesh.node_coords, cell_nodes=mesh.cell_nodes,
                h=float(np.sqrt(mesh.cell_volumes.mean())))


def t4_snapshot(n=40):
    beta = np.array([1.0, 1.0]) / np.sqrt(2.0)
    T = 6.0 * np.sqrt(2.0)
    ic = lambda x1, x2: np.exp(-0.5 * (x1 ** 2 + x2 ** 2))
    mesh = build_triangulated_box_mesh([-3.0, -3.0], [3.0, 3.0], [n, n], periodic=True,
                                       jitter=0.2, seed=n)
    claw = LinearAdvectionDiffusion(mesh, beta=beta[:, None])
    claw.set_initial_condition(ic)
    with tempfile.TemporaryDirectory() as tmp:
        t = TimeStepper(claw, RiemannSolver(claw, p=1), type="rk4", cfl=0.4).run(
            T_end=T, output_times=[T], output_dir=Path(tmp))
    x1, x2 = mesh.cell_centers
    exact = ic(periodic_wrap(x1 - beta[0] * t, -3, 3), periodic_wrap(x2 - beta[1] * t, -3, 3))
    return dict(n=n, t=t, Q=claw.Q[0].copy(), exact=exact,
                node_coords=mesh.node_coords, cell_nodes=mesh.cell_nodes)


JOBS = {}
for _m in T20_MACHS:
    for _n in T20_NREFS:
        JOBS[f"t20_M{_m:.2f}_n{_n}"] = (t20, (_m, _n))
for _n in T21["nrefs"]:
    JOBS[f"t21_n{_n}"] = (explosion, (T21, _n))
for _n in T22["nrefs"]:
    JOBS[f"t22_n{_n}"] = (explosion, (T22, _n))
JOBS["t4_snapshot"] = (t4_snapshot, ())


def run_job(name):
    fn, args = JOBS[name]
    t0 = time.time()
    save(name, fn(*args))
    return name, time.time() - t0


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    names = [n for n in JOBS if not args or any(n.startswith(a) for a in args)]
    if "--resume" in sys.argv:
        names = [n for n in names if not (DATA / f"{n}.pkl").exists()]
    # longest first, so the big meshes are not left for the end
    names.sort(key=lambda n: -(int(n.split("_n")[-1]) if "_n" in n else 0))
    print(f"{len(names)} jobs: {', '.join(names)}", flush=True)
    with ProcessPoolExecutor(max_workers=min(len(names), os.cpu_count() - 1) or 1) as ex:
        futures = {ex.submit(run_job, n): n for n in names}
        for f in as_completed(futures):
            try:
                name, dt = f.result()
                print(f"done {name:18s} {dt:8.1f} s", flush=True)
            except Exception as e:                      # report and keep going
                print(f"FAILED {futures[f]}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
