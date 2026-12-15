"""One command for Section 5.2: run the tests, then build every table and figure.

    python post_processing_utilities/part2/reproduce.py           # tests; run only the missing
                                                                  # simulations; tables and plots
    python post_processing_utilities/part2/reproduce.py --tests   # tests only
    python post_processing_utilities/part2/reproduce.py --fresh   # rerun every simulation (hours)

It stops at the first step that fails. Tables and figures go to docs/final_report/{tables,figures}/part2
and overwrite what is there.

AI USAGE DISCLOSURE: written by an AI coding assistant (Claude, via Claude Code, by Anthropic).
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def step(script, *args):
    print(f"\n=== {script.relative_to(ROOT)} {' '.join(args)}", flush=True)
    if subprocess.run([sys.executable, str(script), *args], cwd=ROOT).returncode:
        sys.exit(f"FAILED: {script.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tests", action="store_true", help="run the tests only")
    group.add_argument("--fresh", action="store_true", help="rerun every simulation")
    args = parser.parse_args()

    step(ROOT / "tests" / "Part2_tests" / "test_part2.py")
    if args.tests:
        return

    step(HERE / "run.py", *([] if args.fresh else ["--resume"]))
    # the fine grids need the results of run.py, so they come after it
    step(HERE / "fine.py", *(["--fresh"] if args.fresh else []))
    step(HERE / "make_report.py")


if __name__ == "__main__":
    main()
