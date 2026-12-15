"""Plot four local P3.6 refinement levels against the exact steady state.

    python tests/Part_5/TS4/P3.6/plot_boundary_layer.py

Read boundary_layer/level_*/solution.npz and save PNG/PDF in figures/.
Show x in [0.8, 1], marking the start of local refinement at x=0.925.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_p3_6 import load_final, load_study
from run_boundary_layer import COARSE_CELLS, LAYER_CELLS, NU, REFINE_START

CASE_DIR = Path(__file__).resolve().parent


def plot_final(input_dir, output_dir):
    study = load_study()
    end_time = study["CASES"][NU][1]
    solutions = []
    for level, cells in enumerate(LAYER_CELLS, start=1):
        source = input_dir / f"level_{level}" / "solution.npz"
        if not source.is_file():
            raise FileNotFoundError(f"{source} not found. Run run_boundary_layer.py first, or set --input-dir.")
        solutions.append(load_final(source, COARSE_CELLS + cells, end_time))

    exact_x = np.linspace(0.8, 1.0, 1001)
    exact_q = study["make_exact"](NU)(end_time, exact_x)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True,
                             layout="constrained")
    visible_values = [exact_q]
    for level, (ax, cells, (x, q, time)) in enumerate(
            zip(axes.flat, LAYER_CELLS, solutions), start=1):
        ax.axvspan(REFINE_START, 1.0, color="gray", alpha=0.07)
        ax.axvline(REFINE_START, color="gray", linestyle=":", linewidth=1,
                   label=rf"Refinement starts: $x={REFINE_START:g}$")
        ax.plot(x, q, "o-", color="red", markerfacecolor="none",
                markersize=4, linewidth=1.2, label="Numerical")
        ax.plot(exact_x, exact_q, "-", color="black", linewidth=1.5,
                label="Exact steady state")
        ax.set(xlim=(0.8, 1.0), xticks=[0.8, 0.85, 0.9, 0.95, 1.0],
               xlabel="$x$", ylabel="$q$",
               title=f"Level {level}: {COARSE_CELLS + cells} total cells, {cells} refined cells\n"
                     + rf"$h_{{\mathrm{{layer}}}}={(1 - REFINE_START) / cells:.6g}$, $t={time:g}$")
        ax.grid(alpha=0.25)
        if level == 1:
            ax.legend(fontsize=9)
        visible_values.append(q[(x >= 0.8) & (x <= 1.0)])
    values = np.concatenate(visible_values)
    padding = max(0.05 * np.ptp(values), 1e-3)
    axes[0, 0].set_ylim(values.min() - padding, values.max() + padding)
    fig.suptitle(r"P3.6 local boundary-layer refinement: $\nu=0.01$, $p=2$"
                 + f"\n{COARSE_CELLS} fixed cells on [0, {REFINE_START:g}]; "
                   f"refinement only on [{REFINE_START:g}, 1]")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"p3_6_boundary_layer_refinement_zoom.{suffix}"
             for suffix in ("png", "pdf")]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=CASE_DIR / "boundary_layer")
    parser.add_argument("--output-dir", type=Path, default=CASE_DIR / "figures")
    args = parser.parse_args(argv)
    try:
        for path in plot_final(args.input_dir, args.output_dir):
            print(path)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
