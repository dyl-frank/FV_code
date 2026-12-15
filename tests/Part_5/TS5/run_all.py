"""Run four p=2 refinement levels for every Part 5 TS5 simulation.

    python tests/Part_5/TS5/run_all.py --list
    python tests/Part_5/TS5/run_all.py --resume
    python tests/Part_5/TS5/run_all.py T23 --resume
    python tests/Part_5/TS5/run_all.py --plot-only

Twenty simulations total: T7 at nu=.001, T23 at Re=100/1000, and T24 at
Re=1000/10000. T24 retains exponential wall clustering (stretch=3).
Save results, settings, and individual run logs under TS5/refinement/.
Then generate contour plots in TS5/figures/ with a shared scale across meshes.
P24 compares speed on [0, 0.3] x [0, 0.1] in four rows by two Re columns;
--plot-only T24 plots available completed results even while other runs continue.
The full 2D suite can take substantial time, especially the finest T24 grids.
--end-time permits a short smoke run; use --out-dir to keep it separate.
"""
import argparse
import contextlib
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from ts5_cases import CASES, HERE, build, mesh_shape, parameter_label, run_directory, settings


def selected_cases(values, parser):
    cases = list(dict.fromkeys(value.upper().replace("P3.", "T") for value in values)) or list(CASES)
    if set(cases) - CASES.keys():
        parser.error("available cases: T7, T23, T24 (or P3.7, P3.23, P3.24)")
    return cases


def validate_levels(levels, cases, parser):
    if levels is None:
        return
    if (len(levels) != 4 or min(levels) < 5
            or any(b != 2*a for a, b in zip(levels, levels[1:]))):
        parser.error("--levels needs exactly four values >=5, each twice the previous")
    if "T24" in cases and any(n % 5 for n in levels):
        parser.error("T24 levels must be divisible by 5 to align x=0 with a mesh node")


def cache_ready(folder, expected):
    try:
        if json.loads((folder / "settings.json").read_text()) != expected:
            return False
        with np.load(folder / "solution.npz") as data:
            times, state = data["t"], data["Q"]
            count = expected["nx"] * expected["ny"]
            variables = 1 if expected["case"] == "T7" else 4
            if (times.shape != (2,) or not np.allclose(times, [0., expected["end_time"]], rtol=0, atol=1e-10)
                    or state.shape != (2, variables, count) or not np.isfinite(state).all()
                    or data["x"].shape != (2, count) or not np.isfinite(data["x"]).all()):
                return False
            if variables == 4:
                rho = state[:, 0]
                if np.any(rho <= 0):
                    return False
                pressure = .4 * (state[:, -1] - .5 * np.sum(state[:, 1:3]**2, axis=1) / rho)
                if np.any(pressure <= 0):
                    return False
            return True
    except (OSError, ValueError, KeyError, EOFError):
        return False


def run_one(case, parameter, n, end_time, output_dir, resume):
    folder = run_directory(output_dir, case, parameter, n)
    expected = settings(case, parameter, n, end_time)
    label = f"{case} {parameter_label(case, parameter)} {expected['nx']}x{expected['ny']}"
    row = dict(case=case, parameter=parameter, nx=expected["nx"], ny=expected["ny"],
               p=2, T=end_time, status="", elapsed_seconds=0., output=str(folder.resolve()))
    if resume and cache_ready(folder, expected):
        print(f"REUSE {label}", flush=True)
        row["status"] = "REUSE"
        return row
    folder.mkdir(parents=True, exist_ok=True)
    # A failed rerun must never retain settings marking older output as complete.
    (folder / "settings.json").unlink(missing_ok=True)
    print(f"START {label}; T={end_time:g}; log: {folder / 'run.log'}", flush=True)
    start = time.perf_counter()
    with (folder / "run.log").open("w", encoding="utf-8") as log:
        log.write(json.dumps(expected, indent=2) + "\n")
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                stepper = build(case, parameter, n)
                final_time = stepper.run(T_end=end_time, output_dir=folder, output_times=[end_time])
                if not np.isclose(final_time, end_time, rtol=0, atol=1e-10):
                    raise ValueError(f"Run stopped at t={final_time}, expected {end_time}")
            (folder / "settings.json").write_text(json.dumps(expected, indent=2) + "\n")
            if not cache_ready(folder, expected):
                (folder / "settings.json").unlink(missing_ok=True)
                raise ValueError("Saved output failed validation")
            row["status"] = "PASS"
        except Exception:
            row["status"] = "FAIL"
            traceback.print_exc(file=log)
    row["elapsed_seconds"] = time.perf_counter() - start
    print(f"{row['status']} {label}; {row['elapsed_seconds']:.1f}s", flush=True)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--levels", nargs="+", type=int, help="four doubling nx values; T24 uses ny=2*nx")
    parser.add_argument("--end-time", type=float, help="override all final times for a short run")
    parser.add_argument("--out-dir", type=Path, default=HERE / "refinement")
    parser.add_argument("--plot-dir", type=Path, default=HERE / "figures")
    parser.add_argument("--resume", action="store_true", help="reuse complete outputs with matching settings")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plot-only", action="store_true")
    modes.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    cases = selected_cases(args.cases, parser)
    validate_levels(args.levels, cases, parser)
    if args.end_time is not None and (not np.isfinite(args.end_time) or args.end_time <= 0):
        parser.error("--end-time must be positive and finite")
    total = 0
    for case in cases:
        config = CASES[case]
        meshes = [mesh_shape(case, n) for n in (args.levels or config["levels"])]
        end = args.end_time if args.end_time is not None else config["end_time"]
        for parameter in config["parameters"]:
            print(f"{case}: {parameter_label(case, parameter)}; p=2; meshes={meshes}; T={end:g}", flush=True)
            total += len(meshes)
    if args.list:
        print(f"{total} simulations; no simulations run")
        return 0
    failed = False
    if not args.plot_only:
        results = []
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for case in cases:
            config = CASES[case]
            end = args.end_time if args.end_time is not None else config["end_time"]
            for parameter in config["parameters"]:
                for n in (args.levels or config["levels"]):
                    results.append(run_one(case, parameter, n, end, args.out_dir, args.resume))
                    with (args.out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
                        writer.writeheader()
                        writer.writerows(results)
        if any(row["status"] == "FAIL" for row in results):
            print("Some runs failed; inspect the per-run logs.", file=sys.stderr)
            failed = True
        else:
            print(f"Completed {total} requested simulations.", flush=True)
    if not args.no_plots:
        command = [sys.executable, str(HERE / "plot_ts5.py"), *cases,
                   "--input-dir", str(args.out_dir.resolve()), "--output-dir", str(args.plot_dir.resolve())]
        if args.levels:
            command += ["--levels", *map(str, args.levels)]
        if args.end_time is not None:
            command += ["--end-time", str(args.end_time)]
        plot_status = subprocess.run(command, cwd=HERE).returncode
        return plot_status or int(failed)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
