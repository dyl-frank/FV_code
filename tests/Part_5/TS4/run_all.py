"""Run uniform refinement studies for Part 5 TS4, with p=2 throughout.

    python tests/Part_5/TS4/run_all.py --list
    python tests/Part_5/TS4/run_all.py
    python tests/Part_5/TS4/run_all.py T9
    python tests/Part_5/TS4/run_all.py --plot-only

Default: T6 and T9, four meshes per viscosity (24 simulations), then plots.
T6 keeps its existing per-viscosity mesh sizes and steady-state end times.
T9 uses 100, 200, 400, 800 cells, periodic boundaries, and final time T=1.
Final solutions: P3.6/convergence/ and P3.9/refinement/. Overlay plots: figures/.
The separate run_boundary_layer.py retains the local T6 refinement study.
"""
import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DRIVER = HERE / "P3.6" / "P3.6Converg.py"
T9_CASES = {nu: ([100, 200, 400, 800], 1.0) for nu in (1e-4, 1e-3, 1e-2)}


def load_study():
    # Keep this interface for the existing T6 plotting/local-refinement scripts.
    # The older convergence driver predates the Part_5/TS4 directory layout.
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "post_processing_utilities"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    return runpy.run_path(str(DRIVER))


def get_cases(study=None):
    if study is None:
        study = load_study()
    return {"T6": study["CASES"], "T9": T9_CASES}


def solution_path(output_dir, case, nu, n):
    return output_dir / f"{case}_nu{nu:.0e}_minmod_n{n}" / "solution.npz"


def make_t9(study, nu, n):
    """Use the periodic Burgers problem from p3.9.py, with p fixed at 2."""
    import numpy as np
    from CLAW import Burgers

    mesh = study["build_1d_cartesian_mesh"](np.linspace(0.0, 1.0, n + 1), periodic=True)
    claw = Burgers(mesh, nu=nu)
    claw.set_initial_condition(lambda x: 0.2 + np.sin(2.0 * np.pi * x) / np.pi)
    # Periodic connectivity supplies both neighbors; no physical boundary data.
    solver = study["RiemannSolver"](claw, p=2)
    return study["TimeStepper"](claw, solver, type="rk4", cfl=0.4)


def run_t6(study, output_dir):
    failed = []
    for nu, (levels, end_time) in study["CASES"].items():
        name = f"T6_nu{nu:.0e}_minmod"
        print(f"START {name}: p=2; uniform cells={levels}", flush=True)
        result = study["convergence_study"](
            study["make_build"](nu, p=2), study["make_exact"](nu), end_time, levels,
            name=name, out_dir=output_dir, expected_order=2, save_solutions=True)
        if result["failed_levels"]:
            failed.append(name)
    return failed


def run_t9(study, output_dir):
    import numpy as np

    failed = []
    for nu, (levels, end_time) in T9_CASES.items():
        for n in levels:
            name = f"T9_nu{nu:.0e}_minmod_n{n}"
            print(f"START {name}: p=2; T={end_time:g}", flush=True)
            stepper = make_t9(study, nu, n)
            final_time = stepper.run(
                T_end=end_time, output_dir=solution_path(output_dir, "T9", nu, n).parent,
                output_times=[end_time * fraction for fraction in (0.25, 0.5, 0.75, 1.0)])
            if (not np.isclose(final_time, end_time, rtol=0, atol=1e-10)
                    or not np.isfinite(stepper.claw.Q).all()):
                failed.append(name)
                print(f"FAILED {name}: incomplete/non-finite final solution", file=sys.stderr)
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", help="T6 and/or T9 (default: both)")
    parser.add_argument("--list", action="store_true", help="show settings without running simulations")
    # Preserve the original --out-dir meaning for existing T6 commands.
    parser.add_argument("--out-dir", type=Path, default=HERE / "P3.6" / "convergence",
                        help="T6 solution/table destination (default: P3.6/convergence)")
    parser.add_argument("--t9-out-dir", type=Path, default=HERE / "P3.9" / "refinement",
                        help="T9 solution destination (default: P3.9/refinement)")
    parser.add_argument("--plot-dir", type=Path, default=HERE / "figures")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", action="store_true", help="plot saved outputs without running")
    mode.add_argument("--no-plots", action="store_true", help="run studies without the suite overlay plots")
    args = parser.parse_args(argv)
    selected = list(dict.fromkeys(value.upper().replace("P3.", "T") for value in args.cases)) or ["T6", "T9"]
    if any(case not in ("T6", "T9") for case in selected):
        parser.error("available cases: T6 (P3.6), T9 (P3.9)")
    study = load_study()
    cases = get_cases(study)
    total = sum(len(levels) for case in selected for levels, _ in cases[case].values())
    for case in selected:
        for nu, (levels, end_time) in cases[case].items():
            print(f"{case}: nu={nu:g}; p=2; uniform cells={levels}; T={end_time:g}", flush=True)
    if args.list:
        print(f"{total} simulations; no simulations run")
        return 0
    if not args.plot_only:
        failed = []
        if "T6" in selected:
            failed += run_t6(study, args.out_dir)
        if "T9" in selected:
            failed += run_t9(study, args.t9_out_dir)
        if failed:
            print(f"FAILED: {', '.join(failed)}", file=sys.stderr)
            return 1
        print(f"Completed {total} simulations.", flush=True)
    if not args.no_plots:
        return subprocess.run([
            sys.executable, str(HERE / "plot_ts4.py"), *selected,
            "--t6-input-dir", str(args.out_dir.resolve()),
            "--t9-input-dir", str(args.t9_out_dir.resolve()),
            "--output-dir", str(args.plot_dir.resolve())], cwd=HERE).returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
