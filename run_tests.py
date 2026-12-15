"""One command for the project's tests (project description, Section 5: "Testing requirement").

    python run_tests.py              # all unit + regression tests, then the bug-injection check
    python run_tests.py --fast       # same, without the bug-injection check
    python run_tests.py -v           # full output of every step instead of one line each
    python run_tests.py --drivers    # additionally run the p3.x.py problem drivers (slow, no pass/fail
                                     # tolerance of their own: they only have to run without error)

What runs (convergence studies are NOT run; see tests/run_all.py --kind converg for those):
    1. src/run_tests.py                    unit tests (Parts 2-5), regression tests (T1, T4, T6, T8,
                                           T14), fast-solver vs NumPy tests, then bug injection
                                           (src/mutation_tests.py): every injected bug must be caught
    2. tests/Part2_tests/test_part2.py     Part 2 unit + regression tests
    3. tests/Part3_tests/test_part3.py     Part 3 unit tests
    4. tests/Part4_tests/test_part4.py     Part 4 unit + regression tests (meshes, T4, T21)
    5. tests/unit/run_tests.py             Part 3 and Part 5 unit tests (reconstruction, limiters, T2 TV,
                                           face gradients, viscous boundaries, manufactured viscous flux)
    6. tests/regressions/Part3/...         T1 accuracy regression
       tests/regressions/Part5/...         T6 steady-state regression
    7. tests/Part{3,5}_tests/bug_injections  inject a bug into a temporary copy of src/ and require the
                                           named test to fail (skipped with --fast)
    8. tests/run_all.py --kind driver      only with --drivers

All tests are deterministic (fixed seeds). The exit code is 0 only if every step passes.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(cmd, verbose):
    """Run one step; returns (exit code, seconds, captured output or None when streamed)."""
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    t = time.perf_counter()
    if verbose:
        code = subprocess.run(cmd, cwd=ROOT, env=env).returncode
        return code, time.perf_counter() - t, None
    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc.returncode, time.perf_counter() - t, proc.stdout


def detail(output):
    """Short result text from a step's output: '90 tests', '61/61 bugs caught', ..."""
    if not output:
        return ""
    parts = []
    ran = re.findall(r"^Ran (\d+) tests?", output, re.M)
    if ran:
        n = sum(map(int, ran))
        parts.append(f"{n} test" + ("" if n == 1 else "s"))
    caught = re.search(r"killed (\d+)/(\d+) mutants", output)
    if caught:
        parts.append(f"{caught.group(1)}/{caught.group(2)} bugs caught")
    skipped = re.search(r"skipped=(\d+)", output)
    if skipped:
        parts.append(f"{skipped.group(1)} skipped")
    return ", ".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="skip the bug-injection (mutation) check")
    ap.add_argument("--drivers", action="store_true", help="also run the p3.x.py problem drivers")
    ap.add_argument("-v", "--verbose", action="store_true", help="show the full output of every step")
    args = ap.parse_args()

    py = sys.executable
    steps = [("src unit/regression tests" + ("" if args.fast else " + bug injection"),
              [py, str(ROOT / "src" / "run_tests.py"), "--budget", "600"]      # cold numba compile on a fresh checkout takes ~2 min
              + (["--no-mutants"] if args.fast else [])),
             ("Part 2 tests", [py, str(ROOT / "tests" / "Part2_tests" / "test_part2.py")]),
             ("Part 3 tests", [py, str(ROOT / "tests" / "Part3_tests" / "test_part3.py")]),
             ("Part 4 tests", [py, str(ROOT / "tests" / "Part4_tests" / "test_part4.py")]),
             ("Part 3 + 5 unit tests", [py, str(ROOT / "tests" / "unit" / "run_tests.py")]),
             ("Part 3 T1 regression", [py, str(ROOT / "tests" / "regressions" / "Part3" / "test_t1_accuracy.py")]),
             ("Part 5 T6 regression", [py, str(ROOT / "tests" / "regressions" / "Part5" / "test_t6_steady.py")])]
    if not args.fast:
        steps += [("Part 3 bug-injection demonstration",
                   [py, str(ROOT / "tests" / "Part3_tests" / "bug_injections" / "test_bug_injection.py")]),
                  ("Part 5 bug-injection demonstration",
                   [py, str(ROOT / "tests" / "Part5_tests" / "bug_injections" / "test_bug_injection.py")])]
    if args.drivers:
        steps.append(("problem drivers (no convergence studies)",
                      [py, str(ROOT / "tests" / "run_all.py"), "--kind", "driver", "--skip-missing"]))

    width = max(len(name) for name, _ in steps)
    results = []
    t0 = time.perf_counter()
    for name, cmd in steps:
        if args.verbose:
            print(f"\n{'=' * 72}\n{name}\n{'=' * 72}", flush=True)
        elif sys.stdout.isatty():                        # live status only on a terminal
            print(f"  running {name} ...", end="\r", flush=True)
        code, secs, output = run_step(cmd, args.verbose)
        results.append((name, code, secs, output))
        if not args.verbose:
            print(f"\033[K  {'PASS' if code == 0 else 'FAIL'}  {name:<{width}}  {secs:6.1f} s  {detail(output)}"
                  if sys.stdout.isatty() else
                  f"  {'PASS' if code == 0 else 'FAIL'}  {name:<{width}}  {secs:6.1f} s  {detail(output)}")

    failed = [r for r in results if r[1] != 0]
    for name, _, _, output in failed:                     # full output only for what failed
        if output:
            print(f"\n{'-' * 72}\nOutput of failed step: {name}\n{'-' * 72}\n{output.rstrip()}")
    total = sum(r[2] for r in results)
    print(f"\n{len(results) - len(failed)}/{len(results)} steps passed in {total:.0f} s"
          + ("" if not failed else "; FAILED: " + ", ".join(r[0] for r in failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
