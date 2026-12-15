"""Extract compact TS1 plotting data from existing simulation output.

Run from any directory; this does not launch simulations.
    python post_processing_utilities/part3/run.py [T1 T2 ...] [--resume]
"""
import argparse

import numpy as np

import cases


def process(name):
    folder, field, _ = cases.TS1[name]
    source = cases.TESTS / folder / "output" / "solution.npz"
    if not source.is_file():
        print(f"MISSING {name}: {source}")
        return False
    with np.load(source) as data:
        times = data["t"]
        # Select actual saved times nearest the quarter times; retain initial/final.
        targets = times[-1] * np.linspace(0.0, 1.0, 5)
        indices = np.unique([np.argmin(np.abs(times - t)) for t in targets])
        x = data["x"]
        values = data[f"f_{field}"][indices]
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name}: non-finite values in {field}")
    cases.DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cases.DATA / f"ts1_{name}.npz", x=x, t=times[indices],
                        values=values, field=field, source=str(source))
    print(f"done {name}: {len(indices)} snapshots, final t = {times[-1]:g}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="TS1 case names, e.g. T1 T14")
    parser.add_argument("--resume", action="store_true", help="skip cached cases")
    args = parser.parse_args()
    failed = False
    for name in cases.selected(args.cases):
        if args.resume and (cases.DATA / f"ts1_{name}.npz").exists():
            print(f"skip {name}: cached")
            continue
        try:
            available = process(name)
            # A requested case must exist; an all-case run tolerates missing outputs.
            failed |= bool(args.cases) and not available
        except Exception as exc:
            print(f"FAILED {name}: {exc}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
