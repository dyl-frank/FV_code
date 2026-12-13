"""Run Part 3 TS2 drivers, Part 2 mesh refinements, plots, and tables.

    python tests/Part_3/TS2/run_all.py --list
    python tests/Part_3/TS2/run_all.py --kind study -j 2 --resume
    python tests/Part_3/TS2/run_all.py T11 --kind study
    python tests/Part_3/TS2/run_all.py --plot-only

Default: original drivers, seven p=2 transient refinement studies, and reports.
T13 runs its original nozzle driver only: Part 2 handles its steady-state study
separately. Logs: TS2/logs/. Plots: TS2/refinement/figures/refinement/.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "src"
POST = HERE.parents[2] / "post_processing_utilities" / "part3"


def discover():
    drivers = {}
    for folder in HERE.iterdir():
        match = re.fullmatch(r"P3\.(\d+)", folder.name)
        if not folder.is_dir() or match is None:
            continue
        number = int(match.group(1))
        script = folder / f"p3.{number}.py"
        if script.is_file():
            drivers[f"T{number}"] = script
    return dict(sorted(drivers.items(), key=lambda item: int(item[0][1:])))


def case_name(value):
    value = value.upper()
    if value.startswith("P3."):
        value = "T" + value[3:]
    return value


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def positive_float(value):
    number = float(value)
    if not 0 < number < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def run_driver(name, script, logs, timeout, threads, kind, resume, levels):
    log = logs / f"{name}.log"
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    # Supply src independently of each driver's import path and launch directory.
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[variable] = str(threads)
    start = time.perf_counter()
    print(f"START {name} ({kind}); log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        stream.write(f"Driver: {script}\nWorking directory: {script.parent}\n\n")
        stream.flush()
        try:
            commands = []
            if kind in ("all", "driver"):
                commands.append([sys.executable, str(script)])
            if kind in ("all", "study") and name != "T13":
                command = [sys.executable, str(POST / "ts2_study.py"), name]
                if resume:
                    command.append("--resume")
                if levels:
                    command += ["--levels", *map(str, levels)]
                commands.append(command)
            status = "PASS"
            for command in commands:
                stream.write(f"\nCommand: {' '.join(command)}\n")
                stream.flush()
                result = subprocess.run(command, cwd=script.parent, env=env,
                                        stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
                if result.returncode:
                    status = f"FAIL (exit {result.returncode})"
                    break
        except subprocess.TimeoutExpired:
            status = f"TIMEOUT ({timeout:g}s)"
        except OSError as exc:
            status = "FAIL (launch error)"
            stream.write(f"\n{exc}\n")
        elapsed = time.perf_counter() - start
        stream.write(f"\nRunner status: {status}; elapsed: {elapsed:.1f}s\n")
    return name, status, elapsed, log


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", type=case_name, help="T5 T11 ... or P3.5 P3.11 ...; default: all")
    parser.add_argument("--list", action="store_true", help="list selected drivers without running them")
    parser.add_argument("-j", "--jobs", type=positive_int, default=1,
                        help="simultaneous drivers (default: 1)")
    parser.add_argument("--threads", type=positive_int, default=1,
                        help="library threads per driver (default: 1)")
    parser.add_argument("--timeout", type=positive_float, help="maximum seconds per driver or study (default: unlimited)")
    parser.add_argument("--kind", choices=("all", "driver", "study"), default="all",
                        help="default: drivers, studies, and plots")
    parser.add_argument("--plot-only", action="store_true", help="plot existing refinement results")
    parser.add_argument("--resume", action="store_true", help="reuse compatible refinement caches with complete snapshot histories")
    parser.add_argument("--levels", type=positive_int, nargs="+", help="override Part 2 mesh levels for studies")
    args = parser.parse_args(argv)
    if args.levels and (len(args.levels) < 2 or min(args.levels) < 10
                        or any(b != 2*a for a, b in zip(args.levels, args.levels[1:]))):
        parser.error("--levels needs at least two levels >=10, each twice its predecessor")
    available = discover()
    unknown = set(args.cases) - available.keys()
    if unknown:
        parser.error(f"Unknown cases: {', '.join(sorted(unknown))}. Available: {', '.join(available)}")
    selected = {name: available[name] for name in (dict.fromkeys(args.cases) if args.cases else available)}
    if args.kind == "study" or args.plot_only:
        if "T13" in args.cases:
            parser.error("T13 has a separate steady-state nozzle study; use --kind driver for its original simulation")
        selected.pop("T13", None)
    if not selected:
        parser.error(f"No TS2 drivers found under {HERE}")
    # Import the lightweight configuration only after argument validation.
    sys.path.insert(0, str(POST))
    import ts2_refinement as study
    if args.list:
        for name, script in selected.items():
            if name == "T13":
                print(f"{name:4} {script.relative_to(HERE)}; p=2; original nozzle driver only")
            else:
                _, levels, times, _ = study.cases.TS2[name]
                print(f"{name:4} {script.relative_to(HERE)}; p=2; meshes={args.levels or levels}; snapshots={times}")
        print(f"{len(selected)} case(s); mode={args.kind}; no simulations run")
        return 0

    def reports():
        transient = [name for name in selected if name != "T13"]
        if not transient:
            return 0
        for script, extra in (("ts2_refinement.py", ["--report-only"]),
                              ("plot_ts2.py", ["--require-complete"])):
            command = [sys.executable, str(POST / script), *transient, *extra]
            if args.levels:
                command += ["--levels", *map(str, args.levels)]
            result = subprocess.run(command, cwd=HERE)
            if result.returncode:
                return result.returncode
        return 0

    if args.plot_only:
        return reports()

    logs = HERE / "logs"
    logs.mkdir(exist_ok=True)
    print(f"Running {len(selected)} case(s), {args.jobs} at a time; logs: {logs}", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_driver, name, script, logs, args.timeout, args.threads, args.kind, args.resume, args.levels)
                   for name, script in selected.items()]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            name, status, elapsed, log = result
            print(f"{status:20} {name:4} {elapsed:.1f}s; log: {log}", flush=True)
    print("\nSummary (PASS means all requested commands for the case exited successfully):")
    for name, status, elapsed, log in sorted(results, key=lambda result: int(result[0][1:])):
        print(f"{name:4} {status:20} {elapsed:.1f}s")
    failed = any(status != "PASS" for _, status, _, _ in results)
    if not failed and args.kind in ("all", "study"):
        return reports()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
