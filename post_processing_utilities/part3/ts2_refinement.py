"""Run and report the p=2 TS2 output-functional mesh refinement study.

    python post_processing_utilities/part3/ts2_refinement.py --resume
    python post_processing_utilities/part3/ts2_refinement.py --report-only

Uses the Part 2 problem definitions and integrals, with p=2/minmod and the
Part 3 flux choices. Results are independent of all existing output folders.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import importlib.util
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ts2_kernels import advance, rhs, rk4, timestep

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("part2_ts2_cases", HERE.parent / "part2" / "cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)
from CLAW import Euler, ShallowWater
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

DEST = cases.ROOT / "tests" / "Part_3" / "TS2" / "refinement"
DATA = DEST / "data"
SETTINGS = dict(p=2, slope_method="minmod", time_integrator="rk4", cfl=0.4,
                version=1, flux_policy="Part3: T5/T12 Rusanov, others HLL")

# Use exactly Part 2's base levels; cached finer meshes do not enter this report.
DEFAULT_LEVELS = {name: list(config[1]) for name, config in cases.TS2.items()}


def cache_ready(name, n):
    """Resume only compatible results that include every requested field snapshot."""
    path = filename(name, n)
    try:
        with np.load(path) as data:
            expected = np.array([0.0] + cases.TS2[name][2])
            if str(data["settings"]) != json.dumps(SETTINGS, sort_keys=True):
                return False
            if int(data["n"]) != n or str(data["flux"]) != ("rusanov" if name in ("T5", "T12") else "hll"):
                return False
            for key in ("t", "plot_t"):
                if data[key].shape != expected.shape or not np.allclose(data[key], expected, rtol=1e-10, atol=1e-12):
                    return False
            shape = (len(expected), data["x"].shape[1])
            if data["plot_rho"].shape != shape or not np.isfinite(data["plot_rho"]).all():
                return False
            if name == "T11" and (data["plot_velocity"].shape != shape or not np.isfinite(data["plot_velocity"]).all()):
                return False
            return data["J"].shape == expected.shape and np.isfinite(data["J"]).all()
    except (OSError, ValueError, KeyError, EOFError):
        return False


def build(name, n):
    claw, old = cases.TS2[name][0](n)
    if name == "T18":
        claw.mesh.cartesian_axes = True
    flux = "rusanov" if name in ("T5", "T12") else "hll"
    solver = RiemannSolver(claw, type=flux, bc=old.bc, p=2, slope_method="minmod")
    mesh = claw.mesh
    kind = 2 if isinstance(claw, Euler) else 1 if isinstance(claw, ShallowWater) else 0
    beta = np.zeros((mesh.dim, mesh.ncells))
    source = np.zeros_like(beta)
    if kind == 0:
        beta[:] = claw.beta
    if kind == 1:
        source[:] = claw.grav * claw.grad_h
    codes = np.zeros_like(mesh.neighbor_cell)
    inflow = np.zeros(claw.Q.shape[0])
    for label, (bc, qb) in solver.bc.items():
        if bc in ("wall", "slipwall"):
            codes[mesh.boundary_labels == label] = 2
        elif bc == "supin":
            codes[mesh.boundary_labels == label] = 1
            rho, velocity, p = qb
            inflow[:] = claw.to_conservative([rho], np.array(velocity)[:, None], [p])[:, 0]
        elif bc != "supout":
            raise ValueError(f"Unsupported boundary {bc}")
    args = (np.ascontiguousarray(mesh.neighbor_cell), np.ascontiguousarray(mesh.cell_widths),
            beta, source, codes, inflow, kind, flux == "hll", float(getattr(claw, "gamma", 1.4)))
    return claw, solver, args


def validate(names=None):
    """Check every case, boundaries and evolved nonzero slopes included."""
    records = []
    for name in (names or cases.TS2):
        claw, solver, args = build(name, 20 if name != "T15" else 100)
        st = TimeStepper(claw, solver, type="rk4", cfl=cases.CFL)
        max_error = 0.0
        # Perturb admissible states to exercise slopes even in initially constant regions.
        phase = np.arange(claw.mesh.ncells)
        claw.Q *= 1.0 + 0.01 * np.sin(0.7 * phase)[None, :]
        for _ in range(5):
            q = claw.Q.copy()
            reference = solver.solve_F(q)
            result = rhs(q, *args)
            scale = max(1.0, np.max(np.abs(reference)))
            err = float(np.max(np.abs(reference - result)) / scale)
            max_error = max(max_error, err)
            np.testing.assert_allclose(result, reference, rtol=2e-12, atol=2e-12 * scale)
            dt = st.compute_minimum_dt()
            np.testing.assert_allclose(timestep(q, args[1], args[2], args[6], args[8], cases.CFL),
                                       dt, rtol=2e-14)
            st.advance_time_step(dt)
            np.testing.assert_allclose(rk4(q, dt, args), claw.Q, rtol=2e-12, atol=2e-12)
        records.append(dict(test=name, max_relative_rhs_difference=max_error, checked_steps=5))
        print(f"validated {name}: relative RHS difference {max_error:.3e}", flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / ("validation_" + "_".join(names) + ".json" if names else "validation.json")).write_text(json.dumps(records, indent=2) + "\n")


def filename(name, n):
    return DATA / f"{name}_n{n:06d}.npz"


def solve(name, n):
    start = time.perf_counter()
    claw, solver, args = build(name, n)
    if solver.p != 2:
        raise ValueError(f"{name}: expected p=2")
    print(f"START {name} n={n}: p=2; snapshots={cases.TS2[name][2]}", flush=True)
    mesh = claw.mesh
    output = cases.TS2[name][3][1]
    times = [0.0] + cases.TS2[name][2]
    values = [output(claw)]
    plot_rho = [claw.Q[0].copy()]
    plot_velocity = [claw.Q[1] / claw.Q[0]] if name == "T11" else []
    t, steps = 0.0, 0
    log_time = start
    for target in times[1:]:
        while t < target:
            claw.Q, t, count = advance(claw.Q, t, target, args, cases.CFL)
            steps += count
            if not np.isfinite(claw.Q).all():
                raise ValueError(f"{name} n={n}: nonfinite state at t={t}")
            if np.min(claw.Q[0]) <= 0 and name != "T5":
                raise ValueError(f"{name} n={n}: nonpositive density at t={t}")
            if isinstance(claw, Euler) and np.min(claw._prim(claw.Q)[3]) <= 0:
                raise ValueError(f"{name} n={n}: nonpositive pressure at t={t}")
            if time.perf_counter() - log_time > 15:
                print(f"running {name} n={n}: t={t:.5g}/{times[-1]}, steps={steps}", flush=True)
                log_time = time.perf_counter()
        values.append(output(claw))
        plot_rho.append(claw.Q[0].copy())
        if name == "T11":
            plot_velocity.append(claw.Q[1] / claw.Q[0])
    DATA.mkdir(parents=True, exist_ok=True)
    path = filename(name, n)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, n=n, t=times, J=values, Q=claw.Q[:1], x=mesh.cell_centers,
                        V=mesh.cell_volumes, wall=time.perf_counter() - start, steps=steps,
                        settings=json.dumps(SETTINGS, sort_keys=True), flux=solver.type,
                        plot_t=times, plot_rho=np.array(plot_rho),
                        **({"plot_velocity": np.array(plot_velocity)} if plot_velocity else {}))
    temporary.replace(path)
    return f"{name} n={n}: J={values[-1]:.10g}, {steps} steps, {time.perf_counter()-start:.1f}s"


def restrict(fine, coarse):
    """Conservative volume average, including the Cartesian forward-step cutout."""
    xf, xc = fine["x"], coarse["x"]
    dim = xc.shape[0]
    h = np.array([np.ptp(xc[k]) / (np.unique(np.round(xc[k], 9)).size - 1) for k in range(dim)])
    origin = xc.min(axis=1) - 0.5 * h
    kc = np.floor((xc - origin[:, None]) / h[:, None]).astype(int)
    kf = np.floor((xf - origin[:, None]) / h[:, None]).astype(int)
    shape = tuple(kc.max(axis=1) + 1)
    ic, jf = np.ravel_multi_index(kc, shape), np.ravel_multi_index(kf, shape)
    size = int(np.prod(shape))
    volume = np.bincount(jf, weights=fine["V"], minlength=size)
    np.testing.assert_allclose(volume[ic], coarse["V"], rtol=1e-10, atol=1e-14)
    integral = np.bincount(jf, weights=fine["Q"][0] * fine["V"], minlength=size)
    return integral[ic] / volume[ic]


def mesh_label(name, n, latex=False):
    if name in ("T11", "T15"):
        return str(n)
    if name == "T18":
        return f"$h=1/{n}$" if latex else f"h=1/{n}"
    return f"${n}^2$" if latex else f"{n}^2"


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(names, levels_override=None):
    summary, latex_rows, table_cells = [], [], []
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.5), constrained_layout=True)
    for ax, name in zip(axes.flat, names):
        levels = levels_override or DEFAULT_LEVELS[name]
        paths = sorted(DATA.glob(f"{name}_n*.npz"))
        runs = []
        for path in paths:
            if int(path.stem.rsplit("n", 1)[1]) not in levels:
                continue
            with np.load(path) as d:
                r = {k: d[k].copy() for k in d.files}
            if str(r["settings"]) != json.dumps(SETTINGS, sort_keys=True):
                raise ValueError(f"Stale cache: {path}")
            if int(r["n"]) in levels:
                runs.append(r)
        runs.sort(key=lambda r: int(r["n"]))
        missing = sorted(set(levels) - {int(r["n"]) for r in runs})
        if missing or len(runs) < 2:
            raise ValueError(f"{name}: missing levels {missing}; run the study first")
        rows = []
        for k, r in enumerate(runs):
            J = float(r["J"][-1])
            rel = diff = float("nan")
            if k:
                coarse = runs[k - 1]
                rel = abs(J - float(coarse["J"][-1])) / abs(J)
                diff = float(np.sum(np.abs(restrict(r, coarse) - coarse["Q"][0]) * coarse["V"])
                             / np.sum(np.abs(coarse["Q"][0]) * coarse["V"]))
            rows.append(dict(test=name, n=int(r["n"]), cells=r["V"].size, T=float(r["t"][-1]),
                             J=J, relative_J_change=rel, relative_L1_change=diff,
                             wall_seconds=float(r["wall"]), flux=str(r["flux"])))
        write_csv(DEST / f"{name}_refinement.csv", rows)
        last = rows[-1]
        summary.append(dict(test=name, reconstruction_order=2, output=cases.TS2[name][3][0],
                            finest_mesh=mesh_label(name, last["n"]), cells=last["cells"], T=last["T"],
                            J=last["J"], J_change_percent=100 * last["relative_J_change"],
                            L1_change_percent=100 * last["relative_L1_change"],
                            below_1_percent="yes" if last["relative_J_change"] < 0.01 else "no"))
        s = summary[-1]
        latex_rows.append(f"{name} & {s['output']} & {mesh_label(name, last['n'], True)} & "
                          f"{s['J']:.7g} & {s['J_change_percent']:.2f}\\% & "
                          f"{s['L1_change_percent']:.2f}\\% & {s['below_1_percent']} " + r"\\")
        table_cells.append([name, s["output"], mesh_label(name, last["n"], True), f"{s['J']:.7g}",
                            f"{s['J_change_percent']:.2f}%", f"{s['L1_change_percent']:.2f}%",
                            s["below_1_percent"]])
        ax.semilogx([r["cells"] for r in rows], [r["J"] for r in rows], "o-", ms=3.5, lw=1.1)
        ax.set(title=f"{name}: {s['output']}", xlabel="cells")
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(9)
    fig.suptitle("Part 3 TS2: p=2, minmod, RK4")
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    suffix = "" if names == list(cases.TS2) else "_" + "_".join(names)
    for ext, dpi in (("pdf", 300), ("png", 300)):
        fig.savefig(DEST / f"ts2_refinement{suffix}.{ext}", dpi=dpi)
    plt.close(fig)
    write_csv(DEST / f"refine_summary{suffix}.csv", summary)
    tex = ("% Part 3 TS2: p=2, minmod, RK4\n" + r"\begin{tabular}{lllrrrr}" + "\n" + r"\hline" + "\n"
           + r"test & output $J$ & finest mesh & $J(T)$ & $|\Delta J|/|J|$ & $L^1$ change & $<1\%$? \\" + "\n"
           + r"\hline" + "\n" + "\n".join(latex_rows) + "\n" + r"\hline" + "\n"
           + r"\end{tabular}" + "\n")
    (DEST / f"refine_summary{suffix}.tex").write_text(tex)
    table_fig, table_ax = plt.subplots(figsize=(11.5, 2.7))
    table_ax.axis("off")
    tab = table_ax.table(cellText=table_cells, colLabels=["test", "output $J$", "finest mesh", "$J(T)$",
                        r"$|\Delta J|/|J|$", "$L^1$ change", "<1%?"], loc="center", cellLoc="center",
                        colWidths=[.06, .30, .12, .15, .13, .13, .08])
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    tab.scale(1, 1.6)
    for (row, col), cell in tab.get_celld().items():
        cell.visible_edges = "TB" if row == 0 else "B" if row == len(summary) else ""
    for ext in ("pdf", "png"):
        table_fig.savefig(DEST / f"refine_summary{suffix}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(table_fig)
    for s in summary:
        print(f"{s['test']}: J={s['J']:.8g}, delta J={s['J_change_percent']:.2f}%, "
              f"L1={s['L1_change_percent']:.2f}%, <1%: {s['below_1_percent']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="T5 T11 T12 T15 T17 T18 T19; default: all")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--levels", type=int, nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.levels and (len(args.levels) < 2 or any(n < 10 for n in args.levels)
                        or any(b != 2 * a for a, b in zip(args.levels, args.levels[1:]))):
        parser.error("--levels requires at least two levels, n>=10, each twice its predecessor")
    unknown = set(args.cases) - cases.TS2.keys()
    if unknown:
        parser.error(f"Unknown TS2 cases: {sorted(unknown)}")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    names = list(dict.fromkeys(args.cases)) or list(cases.TS2)
    if args.report_only:
        report(names, args.levels)
        return
    validate()
    if args.validate_only:
        return
    jobs = [(name, n) for name in names for n in (args.levels or DEFAULT_LEVELS[name])
            if not (args.resume and cache_ready(name, n))]
    # Start the more expensive resolutions first.
    jobs.sort(key=lambda job: job[1] ** (2 if job[0] in ("T11", "T15") else 3), reverse=True)
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(solve, *job): job for job in jobs}
        failed = []
        for future in as_completed(futures):
            try:
                print("done " + future.result(), flush=True)
            except Exception as exc:
                failed.append(futures[future])
                print(f"FAILED {futures[future]}: {exc!r}", flush=True)
    if failed:
        raise RuntimeError(f"Failed runs: {failed}")
    report(names, args.levels)


if __name__ == "__main__":
    main()
