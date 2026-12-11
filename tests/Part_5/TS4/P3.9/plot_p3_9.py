"""Plot P3.9 solution snapshots, with one figure per viscosity.

Run from any working directory:
    python tests/Part_5/TS4/P3.9/plot_p3_9.py

By default, read output.NU.*/solution.npz beside this script and save PNGs
in figures/. Use --input-dir if p3.9.py was run from another directory.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASE_DIR = Path(__file__).resolve().parent
# Match nu_vals and timestepper.run(output_times=...) in p3.9.py (END_TIME = 1).
NU_VALUES = (1.0e-4, 1.0e-3, 1.0e-2)
OUTPUT_TIMES = (0.25, 0.5, 0.75)


def plot_snapshots(source, nu, destination):
    """Save q(x,t) at the requested output times for a single viscosity."""
    with np.load(source) as data:
        times = data["t"]
        x = data["x"][0]
        q = data["f_q"] if "f_q" in data else data["Q"][:, 0, :]

    indices = []
    for time in OUTPUT_TIMES:
        matches = np.flatnonzero(np.isclose(times, time, rtol=0, atol=1e-10))
        if matches.size != 1:
            raise ValueError(f"{source}: expected one snapshot at t = {time:g}.")
        indices.append(int(matches[0]))
    if q.shape != (len(times), len(x)) or not np.all(np.isfinite(q[indices])):
        raise ValueError(f"{source}: expected finite scalar q values at each cell.")

    order = np.argsort(x)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for index in indices:
        ax.plot(x[order], q[index, order], label=f"t = {times[index]:g}")
    ax.set(xlabel=r"$x$", ylabel=r"$q(x,t)$",
           title=rf"P3.9: $\nu = {nu:.0e}$", xlim=(x.min(), x.max()))
    ax.legend()
    ax.grid(alpha=0.25)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"p3_9_nu_{nu:.2e}.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=CASE_DIR,
                        help="Directory containing output.NU.* folders")
    parser.add_argument("--output-dir", type=Path,
                        help="Figure destination (default: INPUT_DIR/figures)")
    args = parser.parse_args()
    destination = args.output_dir or args.input_dir / "figures"
    try:
        for nu in NU_VALUES:
            source = args.input_dir / f"output.NU.{nu:.2e}" / "solution.npz"
            if not source.is_file():
                raise FileNotFoundError(
                    f"{source} not found. Run p3.9.py first, or set --input-dir."
                )
            print(plot_snapshots(source, nu, destination))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
