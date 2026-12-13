"""Run one p=2 TS2 case on Part 2's meshes and save every Part 2 snapshot."""
import argparse

import ts2_refinement as study


def run(name, resume=False, levels=None):
    study.validate([name])
    for n in levels or study.DEFAULT_LEVELS[name]:
        if resume and study.cache_ready(name, n):
            print(f"SKIP {name} n={n}: compatible p=2 snapshots already saved", flush=True)
            continue
        print("done " + study.solve(name, n), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=study.cases.TS2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--levels", nargs="+", type=int)
    args = parser.parse_args()
    run(args.case, args.resume, args.levels)


if __name__ == "__main__":
    main()
