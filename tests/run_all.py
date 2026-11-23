"""Run every test script in tests/*/ and summarize the results.

Each script runs in its own folder (the drivers write ./output there) as a separate
process, with matplotlib's non-interactive backend so nothing blocks on plt.show().
Full output of every script goes to tests/logs/<folder>__<script>.log.

    python tests/run_all.py                      # everything (drivers + convergence studies)
    python tests/run_all.py --kind driver        # only the p3.x.py drivers
    python tests/run_all.py --kind converg       # only the *Converg.py studies
    python tests/run_all.py P3.1 P3.10           # only these folders (glob patterns allowed)
    python tests/run_all.py --exclude P3.7 P3.12 # skip folders (glob patterns allowed)
    python tests/run_all.py --skip-missing       # leave out scripts that cannot run yet
    python tests/run_all.py -j 4                 # 4 scripts at a time
    python tests/run_all.py --list               # show what would run (and what is missing)

Status: PASS (exit 0), FAIL (nonzero exit), MISSING (the script imports a class that does
not exist yet in src/, e.g. Euler or NavierStokes), TIMEOUT. The exit code is 1 if anything
FAILed or timed out.

MISSING is decided before launching: each script's `from <module> import a, b` lines are
checked against src/<module>.py, so scripts waiting on unimplemented classes cost nothing.
"""
import argparse
import fnmatch
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

TESTS = Path(__file__).resolve().parent
LOGS = TESTS / "logs"
SRC = TESTS.parent / "src"
# a name that does not exist yet in one of our modules (e.g. `from CLAW import Euler`);
# a ModuleNotFoundError means a broken sys.path setup, which is reported as FAIL
MISSING_PATTERNS = (r"ImportError: cannot import name",)


def natural_key(path):
    """Sort P3.2 before P3.10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(path))]


def kind_of(script):
    return "converg" if script.stem.lower().endswith("converg") else "driver"


def _matches(name, patterns):
    return any(fnmatch.fnmatch(name.lower(), p.lower()) for p in patterns)


def missing_names(script):
    """Names a script imports from src/<module>.py that the module does not define."""
    missing = []
    text = script.read_text(encoding="utf-8", errors="replace")
    for module, names in re.findall(r"^\s*from\s+(\w+)\s+import\s+([\w\s,()]+?)\s*(?:#.*)?$", text, re.M):
        source = SRC / f"{module}.py"
        if not source.exists():
            continue                              # numpy, scipy, convergence, ...: not checked
        # top-level classes, functions and assignments (e.g. `RiemannSolvers = RiemannSolver`)
        defined = {a or b for a, b in re.findall(r"^(?:class|def)\s+(\w+)|^(\w+)\s*=",
                                                 source.read_text(encoding="utf-8"), re.M)}
        for name in re.split(r"[\s,()]+", names):
            if name and name != "*" and name not in defined:
                missing.append(f"{module}.{name}")
    return missing


def discover(patterns, kind, exclude=()):
    scripts = []
    for folder in sorted((p for p in TESTS.iterdir() if p.is_dir() and p.name not in ("logs", "__pycache__")),
                         key=natural_key):
        if patterns and not _matches(folder.name, patterns):
            continue
        if exclude and _matches(folder.name, exclude):
            continue
        for script in sorted(folder.glob("*.py"), key=natural_key):
            if kind in ("all", kind_of(script)):
                scripts.append(script)
    return scripts


def run_one(script, timeout, threads):
    log = LOGS / f"{script.parent.name}__{script.stem}.log"
    missing = missing_names(script)
    if missing:                                   # cannot run yet: do not launch it
        reason = "needs " + ", ".join(missing)
        log.write_text(reason + "\n", encoding="utf-8")
        return script, "MISSING", 0.0, reason, log

    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    if threads:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[var] = str(threads)
    start = time.perf_counter()
    try:
        proc = subprocess.run([sys.executable, script.name], cwd=script.parent, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              timeout=timeout)
        output, code = proc.stdout, proc.returncode
        if code == 0:
            status = "PASS"
        elif any(re.search(p, output) for p in MISSING_PATTERNS):
            status = "MISSING"
        else:
            status = "FAIL"
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(errors="replace")
        status, code = "TIMEOUT", None
    elapsed = time.perf_counter() - start
    log.write_text(output, encoding="utf-8")

    # last meaningful line of the error, for the summary
    reason = ""
    if status != "PASS":
        lines = [l for l in output.strip().splitlines() if l.strip()]
        reason = lines[-1].strip() if lines else ""
        if status == "TIMEOUT":
            reason = f"exceeded {timeout:.0f} s"
    return script, status, elapsed, reason, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", help="folder names or glob patterns (default: all)")
    ap.add_argument("--kind", choices=("all", "driver", "converg"), default="all")
    ap.add_argument("--exclude", nargs="+", default=[], metavar="FOLDER",
                    help="folder names or glob patterns to skip")
    ap.add_argument("--skip-missing", action="store_true",
                    help="leave out scripts that import classes not implemented yet")
    ap.add_argument("-j", "--jobs", type=int, default=1, help="scripts run in parallel (default 1)")
    ap.add_argument("--timeout", type=float, default=None, help="seconds per script (default: none)")
    ap.add_argument("--list", action="store_true", help="list the scripts and exit")
    args = ap.parse_args()

    scripts = discover(args.folders, args.kind, args.exclude)
    if args.skip_missing:
        scripts = [s for s in scripts if not missing_names(s)]
    if not scripts:
        print("no scripts matched")
        return 1
    if args.list:
        for s in scripts:
            missing = missing_names(s)
            note = f"   (MISSING: needs {', '.join(missing)})" if missing else ""
            print(f"{kind_of(s):8} {str(s.relative_to(TESTS)):28}{note}")
        n_missing = sum(bool(missing_names(s)) for s in scripts)
        print(f"\n{len(scripts)} script(s): {len(scripts) - n_missing} runnable, {n_missing} missing")
        return 0

    LOGS.mkdir(exist_ok=True)
    threads = 1 if args.jobs > 1 else None      # avoid oversubscribing cores when parallel
    print(f"running {len(scripts)} script(s), {args.jobs} at a time; logs in {LOGS}\n")

    results = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, s, args.timeout, threads) for s in scripts]
        for fut in as_completed(futures):
            script, status, elapsed, reason, log = fut.result()
            results.append((script, status, elapsed, reason, log))
            print(f"{status:8} {elapsed:8.1f} s  {script.relative_to(TESTS)}"
                  + (f"   <- {reason}" if reason else ""), flush=True)

    results.sort(key=lambda r: natural_key(r[0]))
    counts = {s: sum(r[1] == s for r in results) for s in ("PASS", "FAIL", "MISSING", "TIMEOUT")}
    print(f"\n{'=' * 72}\nSummary ({time.perf_counter() - t0:.0f} s total)")
    for script, status, elapsed, reason, log in results:
        print(f"  {status:8} {elapsed:8.1f} s  {script.relative_to(TESTS)}")
    print("  " + ", ".join(f"{v} {k.lower()}" for k, v in counts.items() if v))
    bad = [r for r in results if r[1] in ("FAIL", "TIMEOUT")]
    if bad:
        print("\nsee the logs for details:")
        for script, *_, log in bad:
            print(f"  {log}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
