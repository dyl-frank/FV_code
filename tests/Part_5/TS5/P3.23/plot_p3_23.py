"""Plot P3.23 x-velocity, with one contour plot per Reynolds number.

From the repository root:
    python tests/Part_5/TS5/P3.23/plot_p3_23.py
    python tests/Part_5/TS5/P3.23/plot_p3_23.py --time 24

By default, use the final snapshot in output.RE.*/solution.npz beside this
script and save PNGs in figures/. --time selects the nearest saved snapshot.
The color scale runs from zero to V_LID as defined in p3.23.py.
"""

import argparse
import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASE_DIR = Path(__file__).resolve().parent


def lid_velocity():
    # Read the parameter without importing p3.23.py, which runs the simulation.
    source = CASE_DIR / "p3.23.py"
    for statement in ast.parse(source.read_text()).body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "V_LID"
            for target in statement.targets
        ):
            value = float(ast.literal_eval(statement.value))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{source}: V_LID must be finite and positive.")
            return value
    raise ValueError(f"{source}: no V_LID assignment found.")


def plot_snapshot(source, reynolds, destination, time=None):
    with np.load(source) as data:
        times = data["t"]
        if time is not None and (not np.isfinite(time) or not times.min() <= time <= times.max()):
            raise ValueError(f"{source}: choose a time between {times.min():g} and {times.max():g}.")
        index = int(np.argmax(times) if time is None else np.argmin(abs(times - time)))
        actual_time = float(times[index])
        centers = data["x"]
        if "f_v" in data:
            velocity = data["f_v"][index]
        else:
            state = data["Q"][index]
            if np.any(state[0] <= 0):
                raise ValueError(f"{source}: density must be positive to compute velocity.")
            velocity = state[1:3] / state[0]
        x_velocity = velocity[0]

    if centers.ndim != 2 or centers.shape[0] != 2:
        raise ValueError(f"{source}: expected two-dimensional cell centers.")
    if velocity.shape != centers.shape or not np.all(np.isfinite(x_velocity)):
        raise ValueError(f"{source}: expected finite two-dimensional velocity at each cell.")
    x, y = (np.unique(axis) for axis in centers)
    if len(x) * len(y) != x_velocity.size:
        raise ValueError(f"{source}: expected a complete Cartesian grid.")
    order = np.lexsort((centers[0], centers[1]))
    grid = x_velocity[order].reshape(len(y), len(x))
    low, high = 0.0, lid_velocity()

    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    contours = ax.contourf(x, y, np.clip(grid, low, high),
                           levels=np.linspace(low, high, 41), cmap="viridis")
    fig.colorbar(contours, ax=ax, label=r"X-velocity $v_x$", ticks=np.linspace(low, high, 6))
    ax.set(xlabel=r"$x$", ylabel=r"$y$", aspect="equal",
           title=f"P3.23: x-velocity, Re = {reynolds:g}, t = {actual_time:g}")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"p3_23_x_velocity_Re_{reynolds:g}_t_{actual_time:g}.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"{source}: t = {actual_time:g}\n{output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=CASE_DIR,
                        help="Directory containing output.RE.* folders")
    parser.add_argument("--output-dir", type=Path, help="Figure destination")
    parser.add_argument("--time", type=float, help="Requested time (nearest saved snapshot)")
    args = parser.parse_args()
    destination = args.output_dir or args.input_dir / "figures"
    try:
        sources = sorted(args.input_dir.glob("output.RE.*/solution.npz"),
                         key=lambda path: float(path.parent.name.removeprefix("output.RE.")))
        if not sources:
            raise FileNotFoundError(
                f"No output.RE.*/solution.npz in {args.input_dir}. "
                "Run p3.23.py first, or set --input-dir."
            )
        for source in sources:
            reynolds = float(source.parent.name.removeprefix("output.RE."))
            plot_snapshot(source, reynolds, destination, args.time)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
