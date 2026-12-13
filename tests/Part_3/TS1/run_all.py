"""Run Part 3 TS1 drivers, refinement studies, and Part 2-style plots.

    python tests/Part_3/TS1/run_all.py --list
    python tests/Part_3/TS1/run_all.py T1 T2 -j 2
    python tests/Part_3/TS1/run_all.py --kind driver
    python tests/Part_3/TS1/run_all.py --kind study
    python tests/Part_3/TS1/run_all.py --plot-only

Default: all eight drivers and all eight p=2 refinement studies, followed by
plots and tables. Each case has its own log. Refinement data, figures and tables
are stored under TS1/refinement/. The finest 2D meshes can take substantial time.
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


def run_driver(name, script, logs, timeout, threads, kind):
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
            if kind in ("all", "study"):
                commands.append([sys.executable, str(POST / "ts1_study.py"), name])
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
    parser.add_argument("cases", nargs="*", type=case_name, help="T1 T2 ... or P3.1 P3.2 ...; default: all")
    parser.add_argument("--list", action="store_true", help="list selected drivers without running them")
    parser.add_argument("-j", "--jobs", type=positive_int, default=1,
                        help="simultaneous drivers (default: 1)")
    parser.add_argument("--threads", type=positive_int, default=1,
                        help="library threads per driver (default: 1)")
    parser.add_argument("--timeout", type=positive_float, help="maximum seconds per driver or study (default: unlimited)")
    parser.add_argument("--kind", choices=("all", "driver", "study"), default="all",
                        help="default: drivers, studies, and plots")
    parser.add_argument("--plot-only", action="store_true", help="plot existing refinement results")
    args = parser.parse_args(argv)
    available = discover()
    unknown = set(args.cases) - available.keys()
    if unknown:
        parser.error(f"Unknown cases: {', '.join(sorted(unknown))}. Available: {', '.join(available)}")
    selected = {name: available[name] for name in (dict.fromkeys(args.cases) if args.cases else available)}
    if not selected:
        parser.error(f"No TS1 drivers found under {HERE}")
    # Import the lightweight configuration only after argument validation.
    sys.path.insert(0, str(POST))
    import ts1_cases
    if args.list:
        for name, script in selected.items():
            _, _, levels, end, _, _ = ts1_cases.TS1[name]
            print(f"{name:4} {script.relative_to(HERE)}; p=2; meshes={levels}; T={end:g}")
        if "T8" in selected and args.kind != "driver":
            print("T8 snapshots: meshes=[100, 400, 1600]; t=[0.4, 0.8, 1.0]")
        print(f"{len(selected)} case(s); mode={args.kind}; no simulations run")
        return 0

    if args.plot_only:
        return subprocess.run([sys.executable, str(POST / "plot_ts1.py"), *selected], cwd=HERE).returncode

    logs = HERE / "logs"
    logs.mkdir(exist_ok=True)
    print(f"Running {len(selected)} case(s), {args.jobs} at a time; logs: {logs}", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_driver, name, script, logs, args.timeout, args.threads, args.kind)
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
        return subprocess.run([sys.executable, str(POST / "plot_ts1.py"), *selected], cwd=HERE).returncode
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
