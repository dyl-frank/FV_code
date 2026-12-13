"""Plot the 12 final P3.6 solutions on x in [0.8, 1].

    python tests/Part_5/TS4/P3.6/plot_p3_6.py

Columns are viscosity values; rows are refinement levels, coarse to fine.
Each panel overlays the exact steady-state solution as a solid black curve.
Reads run_all.py outputs from convergence/ and writes PNG/PDF to figures/.
"""
import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parent))
from run_all import load_study


def load_final(source, ncells, end_time):
    """Read and check the final scalar solution of a completed study run."""
    with np.load(source) as data:
        times = data["t"]
        x = data["x"][0]
        q = data["Q"][:, 0, :]
    if (times.ndim != 1 or not times.size or not np.isfinite(times).all()
            or not np.isclose(times[-1], end_time, rtol=0, atol=1e-10)
            or np.any(np.diff(times) <= 0)):
        raise ValueError(f"{source}: expected completed run ending at t={end_time:g}")
    if (x.shape != (ncells,) or q.shape != (len(times), ncells)
            or not np.isfinite(x).all() or not np.isfinite(q[-1]).all()):
        raise ValueError(f"{source}: expected {ncells} finite coordinates and final q values")
    order = np.argsort(x)
    return x[order], q[-1, order], times[-1]


def plot_final(input_dir, output_dir):
    study = load_study()
    cases = study["CASES"]
    # Validate all outputs before creating the figure.
    solutions = {}
    for nu, (levels, end_time) in cases.items():
        for n in levels:
            source = input_dir / f"T6_nu{nu:.0e}_minmod_n{n}" / "solution.npz"
            if not source.is_file():
                raise FileNotFoundError(f"{source} not found. Run TS4/run_all.py first, or set --input-dir.")
            solutions[nu, n] = load_final(source, n, end_time)

    fig, axes = plt.subplots(4, 3, figsize=(13, 13), sharex=True,
                             sharey="col", layout="constrained")
    for column, (nu, (levels, _)) in enumerate(cases.items()):
        exact_x = np.linspace(0.8, 1.0, 1001)
        exact_q = study["make_exact"](nu)(0.0, exact_x)
        visible_values = [exact_q]
        for row, n in enumerate(levels):
            ax = axes[row, column]
            x, q, time = solutions[nu, n]
            ax.plot(x, q, "o-", color="red", markerfacecolor="none",
                    markersize=4, linewidth=1.2, label="Numerical")
            ax.plot(exact_x, exact_q, "-", color="black", linewidth=1.5,
                    label="Exact steady state")
            if row == 0:
                ax.legend(fontsize=8)
            ax.set_xlim(0.8, 1.0)
            ax.set_xticks([0.8, 0.85, 0.9, 0.95, 1.0])
            ax.set_title(rf"$\nu={nu:g}$, $N={n}$, $t={time:g}$", fontsize=11)
            if column == 0:
                ax.set_ylabel(f"Level {row + 1}\n$q$")
            if row == 3:
                ax.set_xlabel("$x$")
            visible = (x >= 0.8) & (x <= 1.0)
            visible_values.append(q[visible])
            ax.grid(alpha=0.25)
        # Share a y scale within each column, using only the zoomed window.
        values = np.concatenate(visible_values)
        low, high = values.min(), values.max()
        padding = max(0.05 * (high - low), 1e-3)
        axes[0, column].set_ylim(low - padding, high + padding)
    fig.suptitle(r"P3.6 final solutions: $p=2$, uniform meshes, $x\in[0.8,1]$")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"p3_6_final_refinement_zoom.{suffix}" for suffix in ("png", "pdf")]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=CASE_DIR / "convergence",
                        help="directory containing the 12 refinement output folders")
    parser.add_argument("--output-dir", type=Path, default=CASE_DIR / "figures",
                        help="destination for the PNG and PDF")
    args = parser.parse_args(argv)
    try:
        for path in plot_final(args.input_dir, args.output_dir):
            print(path)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
