"""Plot P3.23 speed at the five output_times requested by p3.23.py.

From the repository root:
    python tests/Part_5/TS5/P3.23/plot_p3_23.py

Read output.RE.*/solution.npz beside this script and save one five-panel PNG
per Reynolds number in figures/. Read the snapshot times and V_LID from the
driver without running its simulations. All panels share the scale 0..V_LID.
"""

import argparse
import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASE_DIR = Path(__file__).resolve().parent


def driver_settings():
    source = CASE_DIR / "p3.23.py"
    tree = ast.parse(source.read_text())
    parameters = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id in ("END_TIME", "V_LID"):
                    parameters[target.id] = float(ast.literal_eval(statement.value))
    if (set(parameters) != {"END_TIME", "V_LID"}
            or any(not np.isfinite(value) or value <= 0 for value in parameters.values())):
        raise ValueError(f"{source}: expected positive, finite END_TIME and V_LID.")
    expressions = [keyword.value for node in ast.walk(tree)
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr == "run" for keyword in node.keywords
                   if keyword.arg == "output_times"]
    if len(expressions) != 1:
        raise ValueError(f"{source}: expected one run(output_times=...) expression.")
    # Evaluate only the driver's time expression, with its constants and range;
    # importing or executing the entire driver would launch the simulations.
    expression = compile(ast.Expression(body=expressions[0]), str(source), "eval")
    times = np.asarray(eval(expression, {"__builtins__": {}, "range": range, **parameters}), dtype=float)
    if (times.shape != (5,) or not np.isfinite(times).all()
            or np.any(times <= 0) or np.any(np.diff(times) <= 0)
            or np.any(times > parameters["END_TIME"])):
        raise ValueError(f"{source}: output_times must specify five increasing times in (0, END_TIME].")
    return parameters["V_LID"], times


def plot_snapshots(source, reynolds, destination, lid_speed, requested_times):
    with np.load(source) as data:
        times = data["t"]
        if times.ndim != 1 or not times.size or not np.isfinite(times).all():
            raise ValueError(f"{source}: expected a finite, nonempty snapshot time array.")
        indices = []
        for requested in requested_times:
            matches = np.flatnonzero(np.isclose(times, requested, rtol=0., atol=1e-8))
            if not matches.size:
                raise ValueError(f"{source}: missing requested snapshot t={requested:g}. "
                                 "Rerun p3.23.py to save the driver output_times.")
            indices.append(int(matches[0]))
        actual_times = times[indices]
        centers = data["x"]
        if "f_v" in data:
            velocity = data["f_v"][indices]
        else:
            state = data["Q"][indices]
            if np.any(state[:, 0] <= 0):
                raise ValueError(f"{source}: density must be positive to compute velocity.")
            velocity = state[:, 1:3] / state[:, 0, None, :]

    if centers.ndim != 2 or centers.shape[0] != 2:
        raise ValueError(f"{source}: expected two-dimensional cell centers.")
    if velocity.shape != (5,) + centers.shape or not np.isfinite(velocity).all():
        raise ValueError(f"{source}: expected finite two-dimensional velocity at each cell and time.")
    speed = np.linalg.norm(velocity, axis=1)
    x, y = (np.unique(axis) for axis in centers)
    if len(x) * len(y) != speed.shape[1] or np.unique(centers, axis=1).shape[1] != speed.shape[1]:
        raise ValueError(f"{source}: expected a complete Cartesian grid.")
    order = np.lexsort((centers[0], centers[1]))
    grids = speed[:, order].reshape(5, len(y), len(x))
    levels = np.linspace(0., lid_speed, 41)

    fig, axes = plt.subplots(1, 5, figsize=(19, 4.7), sharex=True, sharey=True,
                             layout="constrained")
    for ax, grid, time in zip(axes, grids, actual_times):
        contours = ax.contourf(x, y, np.clip(grid, 0., lid_speed), levels=levels, cmap="viridis")
        ax.set(xlabel=r"$x$", aspect="equal", title=f"t = {time:g}")
    axes[0].set_ylabel(r"$y$")
    fig.colorbar(contours, ax=list(axes), location="bottom", shrink=.65,
                 label=r"Velocity magnitude $|\mathbf{v}|$", ticks=np.linspace(0., lid_speed, 6))
    fig.suptitle(f"P3.23: velocity magnitude, Re = {reynolds:g}")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"p3_23_speed_Re_{reynolds:g}_snapshots.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"{source}: times = {', '.join(f'{time:g}' for time in actual_times)}\n{output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=CASE_DIR,
                        help="Directory containing output.RE.* folders")
    parser.add_argument("--output-dir", type=Path, help="Figure destination")
    args = parser.parse_args()
    destination = args.output_dir or args.input_dir / "figures"
    try:
        lid_speed, requested_times = driver_settings()
        sources = sorted(args.input_dir.glob("output.RE.*/solution.npz"),
                         key=lambda path: float(path.parent.name.removeprefix("output.RE.")))
        if not sources:
            raise FileNotFoundError(
                f"No output.RE.*/solution.npz in {args.input_dir}. "
                "Run p3.23.py first, or set --input-dir."
            )
        for source in sources:
            reynolds = float(source.parent.name.removeprefix("output.RE."))
            plot_snapshots(source, reynolds, destination, lid_speed, requested_times)
    except (OSError, KeyError, ValueError, NameError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
