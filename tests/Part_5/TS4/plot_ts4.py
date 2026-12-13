"""Plot final TS4 solutions: one three-panel figure each for T6 and T9.

    python tests/Part_5/TS4/plot_ts4.py
    python tests/Part_5/TS4/plot_ts4.py T6

Each viscosity has one subplot overlaying all four uniform refinement levels.
T6 shows x in [0.8, 1] and the exact steady state; T9 shows x in [0, 1]
at T=1 with its Cole-Hopf exact solution. Numerical curves use the TS1/TS2
Viridis refinement colors, hollow markers, and distinct line styles.
Save PNG and PDF figures under TS4/figures/ by default.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_all import HERE, get_cases, load_study, solution_path
from t9_exact import exact as t9_exact

STYLES = (("o", "-"), ("s", "--"), ("^", "-."), ("D", ":"))


def load_final(source, n, end_time):
    with np.load(source) as data:
        times = data["t"]
        x = data["x"][0]
        q = data["Q"][:, 0, :]
    if (times.ndim != 1 or not times.size or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
            or not np.isclose(times[-1], end_time, rtol=0, atol=1e-10)):
        raise ValueError(f"{source}: expected completed run ending at T={end_time:g}")
    if (x.shape != (n,) or q.shape != (times.size, n)
            or not np.isfinite(x).all() or not np.isfinite(q[-1]).all()):
        raise ValueError(f"{source}: expected {n} finite coordinates and final q values")
    order = np.argsort(x)
    return x[order], q[-1, order]


def plot_case(case, configuration, input_dir, output_dir, study):
    solutions = {}
    for nu, (levels, end_time) in configuration.items():
        for n in levels:
            source = solution_path(input_dir, case, nu, n)
            if not source.is_file():
                raise FileNotFoundError(
                    f"{source} not found. Run run_all.py {case} first, or set --{case.lower()}-input-dir.")
            solutions[nu, n] = load_final(source, n, end_time)

    limits = (0.8, 1.0) if case == "T6" else (0.0, 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    for ax, (nu, (levels, end_time)) in zip(axes, configuration.items()):
        visible_values = []
        # Match part3/plot_ts1.py::colors and part3/plot_ts2.py::line_levels.
        colors = plt.cm.viridis(np.linspace(0.85, 0.15, len(levels)))
        for n, (marker, linestyle), color in zip(levels, STYLES, colors):
            x, q = solutions[nu, n]
            visible = (x >= limits[0]) & (x <= limits[1])
            visible_values.append(q[visible])
            # Keep individual markers readable on the finest meshes.
            markevery = max(1, int(visible.sum()) // 30)
            ax.plot(x, q, color=color, marker=marker, linestyle=linestyle,
                    markerfacecolor="none", markersize=4, linewidth=1.2,
                    markevery=markevery, label=f"N = {n}")
        exact_x = np.linspace(*limits, 1001)
        if case == "T6":
            exact_q = study["make_exact"](nu)(end_time, exact_x)
            exact_label = "Exact steady state"
        else:
            # Add dense samples around the thin viscous transition at x=0.5+mt.
            center = (0.5 + 0.2 * end_time) % 1.0
            half_width = max(20.0 * nu, 0.005)
            local = np.linspace(center - half_width, center + half_width, 1001) % 1.0
            exact_x = np.unique(np.concatenate((exact_x, local)))
            exact_q = t9_exact(end_time, exact_x, nu)
            exact_label = "Exact (Cole–Hopf)"
        ax.plot(exact_x, exact_q, color="black", linewidth=1.5, label=exact_label)
        visible_values.append(exact_q)
        values = np.concatenate(visible_values)
        padding = max(0.05 * np.ptp(values), 1e-3)
        ax.set(xlim=limits, ylim=(values.min() - padding, values.max() + padding),
               xlabel="$x$", ylabel="$q$", title=rf"$\nu={nu:g}$, $T={end_time:g}$")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
    fig.suptitle(f"{case}: four uniform refinement levels, p=2")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"{case.lower()}_refinement_overlay.{suffix}" for suffix in ("png", "pdf")]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="T6 and/or T9 (default: both)")
    parser.add_argument("--t6-input-dir", type=Path, default=HERE / "P3.6" / "convergence")
    parser.add_argument("--t9-input-dir", type=Path, default=HERE / "P3.9" / "refinement")
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    args = parser.parse_args(argv)
    selected = list(dict.fromkeys(value.upper().replace("P3.", "T") for value in args.cases)) or ["T6", "T9"]
    if any(case not in ("T6", "T9") for case in selected):
        parser.error("available cases: T6 (P3.6), T9 (P3.9)")
    study = load_study()
    cases = get_cases(study)
    try:
        for case in selected:
            source = args.t6_input_dir if case == "T6" else args.t9_input_dir
            for path in plot_case(case, cases[case], source, args.output_dir, study):
                print(path)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
