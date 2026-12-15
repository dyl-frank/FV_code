"""Create TS5 contour comparisons with four refinement panels per figure.

    python tests/Part_5/TS5/plot_ts5.py
    python tests/Part_5/TS5/plot_ts5.py T23

T7 plots q; T23 and T24 plot horizontal velocity, separately for each Re.
Use filled Viridis contours with thin black contour lines, following Part 3.
All four panels of a figure use identical contour levels and one colorbar.
Read TS5/refinement/; save PNG/PDF figures in TS5/figures/ by default.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_all import cache_ready, selected_cases, validate_levels
from ts5_cases import CASES, HERE, mesh_shape, parameter_label, run_directory, settings


def read_field(folder, case, parameter, n, end_time):
    expected = settings(case, parameter, n, end_time)
    if not cache_ready(folder, expected):
        raise ValueError(f"{folder}: missing, incomplete, or incompatible results. "
                         "Run run_all.py first with the same mesh and time options.")
    with np.load(folder / "solution.npz") as data:
        centers = data["x"]
        state = data["Q"][-1]
    field = state[0] if case == "T7" else state[1] / state[0]
    xs, ix = np.unique(centers[0], return_inverse=True)
    ys, iy = np.unique(centers[1], return_inverse=True)
    nx, ny = mesh_shape(case, n)
    if (xs.size, ys.size) != (nx, ny) or np.unique(iy * nx + ix).size != nx * ny:
        raise ValueError(f"{folder}: expected a complete {nx}x{ny} Cartesian mesh")
    grid = np.empty((ny, nx))
    grid[iy, ix] = field
    return xs, ys, grid


def plot_case(case, parameter, levels, end_time, input_dir, output_dir):
    runs = [read_field(run_directory(input_dir, case, parameter, n), case, parameter, n, end_time)
            for n in levels]
    low = min(float(grid.min()) for _, _, grid in runs)
    high = max(float(grid.max()) for _, _, grid in runs)
    if low == high:
        margin = max(abs(low), 1.) * 1e-6
        low, high = low - margin, high + margin
    filled_levels = np.linspace(low, high, 31)
    line_levels = np.linspace(low, high, 11)[1:-1]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6) if case == "T24" else (11, 9),
                             sharex=True, sharey=True, layout="constrained")
    for level, (ax, n, (x, y, grid)) in enumerate(zip(axes.flat, levels, runs), start=1):
        filled = ax.contourf(x, y, grid, levels=filled_levels, cmap="viridis")
        applicable = line_levels[(line_levels > grid.min()) & (line_levels < grid.max())]
        if applicable.size:
            ax.contour(x, y, grid, levels=applicable, colors="black", linewidths=.35)
        nx, ny = mesh_shape(case, n)
        ax.set(xlabel="$x$", ylabel="$y$", aspect="equal",
               title=f"Level {level}: {nx} × {ny} cells")
        if case == "T24":
            ax.plot([0., 1.], [0., 0.], color="black", linewidth=2, clip_on=False)
    field_label = "$q$" if case == "T7" else r"$v_x$"
    fig.colorbar(filled, ax=list(axes.flat), label=field_label, shrink=.85)
    fig.suptitle(f"{case}: {parameter_label(case, parameter)}, p=2, T={end_time:g}; "
                 + ("scalar q" if case == "T7" else "horizontal velocity")
                 + ("\nMeshes clustered toward the plate (stretch=3)" if case == "T24" else ""))
    output_dir.mkdir(parents=True, exist_ok=True)
    label = f"nu{parameter:.0e}" if case == "T7" else f"Re{parameter:g}"
    stem = f"{case.lower()}_{label}_{CASES[case]['field']}_refinement_contours"
    paths = [output_dir / f"{stem}.{suffix}" for suffix in ("png", "pdf")]
    for path in paths:
        fig.savefig(path, dpi=250)
    plt.close(fig)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--input-dir", type=Path, default=HERE / "refinement")
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    parser.add_argument("--levels", type=int, nargs="+")
    parser.add_argument("--end-time", type=float, help="expected final time if the run used an override")
    args = parser.parse_args(argv)
    cases = selected_cases(args.cases, parser)
    validate_levels(args.levels, cases, parser)
    if args.end_time is not None and (not np.isfinite(args.end_time) or args.end_time <= 0):
        parser.error("--end-time must be positive and finite")
    try:
        for case in cases:
            config = CASES[case]
            levels = args.levels or config["levels"]
            end_time = args.end_time if args.end_time is not None else config["end_time"]
            for parameter in config["parameters"]:
                for path in plot_case(case, parameter, levels, end_time, args.input_dir, args.output_dir):
                    print(path)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
