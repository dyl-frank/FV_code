"""Plot P3.7 scalar q on the two-dimensional Cartesian domain.

From the repository root:
    python tests/Part_5/TS5/P3.7/plot_p3_7.py
    python tests/Part_5/TS5/P3.7/plot_p3_7.py --time 2

The default is the final snapshot. --time selects the nearest saved time.
Read output/solution.npz beside this script unless an input path is supplied.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASE_DIR = Path(__file__).resolve().parent


def plot_snapshot(source, destination=None, time=None):
    with np.load(source) as data:
        times = data["t"]
        if time is not None and (not np.isfinite(time) or not times.min() <= time <= times.max()):
            raise ValueError(f"Choose a time between {times.min():g} and {times.max():g}.")
        index = int(np.argmax(times) if time is None else np.argmin(abs(times - time)))
        actual_time = float(times[index])
        centers = data["x"]
        # Retain just one snapshot rather than the entire saved time history.
        q = (data["f_q"][index] if "f_q" in data else data["Q"][index, 0]).copy()

    if centers.ndim != 2 or centers.shape[0] != 2:
        raise ValueError("Expected two-dimensional cell centers.")
    if q.shape != (centers.shape[1],) or not np.all(np.isfinite(q)):
        raise ValueError("Expected one finite scalar q value per cell.")
    x1, x2 = (np.unique(axis) for axis in centers)
    if len(x1) * len(x2) != q.size:
        raise ValueError("Expected the complete Cartesian grid used by P3.7.")
    order = np.lexsort((centers[0], centers[1]))
    grid = q[order].reshape(len(x2), len(x1))

    low, high = 0.0, 0.67
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    contours = ax.contourf(x1, x2, np.clip(grid, low, high),
                           levels=np.linspace(low, high, 41), cmap="viridis")
    fig.colorbar(contours, ax=ax, label=r"$q(x,t)$", ticks=np.linspace(low, high, 6))
    ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$", aspect="equal",
           title=f"P3.7: q at t = {actual_time:.6g}")

    destination = Path(destination) if destination else source.parent.parent / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"p3_7_q_t_{actual_time:.6g}.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Snapshot: t = {actual_time:.10g}\n{output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path,
                        default=CASE_DIR / "output" / "solution.npz")
    parser.add_argument("--time", type=float, help="Requested time (nearest saved snapshot)")
    parser.add_argument("--output-dir", type=Path, help="Figure destination")
    args = parser.parse_args()
    try:
        plot_snapshot(args.input, args.output_dir, args.time)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
