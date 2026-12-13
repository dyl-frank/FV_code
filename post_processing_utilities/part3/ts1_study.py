"""Run one Part 3 TS1 refinement study using Part 2's meshes and output times."""
import argparse
import pickle
import tempfile
from pathlib import Path

import numpy as np

import ts1_cases as cases
from convergence import convergence_study


def save(name, result):
    cases.DATA.mkdir(parents=True, exist_ok=True)
    with (cases.DATA / f"{name}.pkl").open("wb") as stream:
        pickle.dump(result, stream)


def run(name):
    _, _, levels, end, rate, variables = cases.TS1[name]
    mod = cases.ts1_module(name)
    print(f"{name}: p=2; meshes={levels}; T={end:g}", flush=True)
    result = convergence_study(
        cases.ts1_builder(name), mod.exact, end, levels, name=f"{name}_p2",
        out_dir=cases.TESTS / cases.TS1[name][0] / "convergence",
        dt_over_h=None if rate is None else rate(mod), var_names=variables,
        expected_order=2 if name in ("T1", "T3", "T4", "T16") else None,
        plot=False)
    if result["failed_levels"]:
        raise ValueError(f"{name}: failed levels {result['failed_levels']}")
    result["p"] = 2
    save(f"ts1_{name}", result)
    if name == "T8":
        snapshots = {}
        for n in (100, 400, 1600):
            stepper = cases.ts1_builder(name)(n)
            dt = 0.4 * float(stepper.claw.mesh.cell_widths.min())
            stepper.compute_minimum_dt = lambda dt=dt: dt
            with tempfile.TemporaryDirectory() as tmp:
                final = stepper.run(T_end=1.0, output_times=[0.4, 0.8, 1.0], output_dir=Path(tmp))
                with np.load(Path(tmp) / "solution.npz") as data:
                    times, states = data["t"], data["Q"]
                if not np.isclose(final, 1.0) or not np.isfinite(states).all():
                    raise ValueError(f"T8: invalid snapshots at n={n}")
                if not np.allclose(times, [0.0, 0.4, 0.8, 1.0]):
                    raise ValueError(f"T8: unexpected output times {times}")
                snapshots[n] = dict(x=stepper.claw.cell_centers[0], t=times, Q=states, p=2)
        save("snap_T8", snapshots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=cases.TS1)
    args = parser.parse_args()
    run(args.case)


if __name__ == "__main__":
    main()
