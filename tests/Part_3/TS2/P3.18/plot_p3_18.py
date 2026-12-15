"""Plot each dumped P3.18 density at solver steps 230 through 360, inclusive.

    python tests/Part_3/TS2/P3.18/plot_p3_18.py [path/to/solution.npz]

Requires step metadata from the updated TimeStepper. Figures and a density
statistics CSV go in figures/ beside the input. Each plot uses its own finite
density range and reports extrema, nonfinite cells, and nonpositive cells.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection, PolyCollection
import numpy as np


CASE_DIR = Path(__file__).resolve().parent


def latest_output():
    candidates = list(CASE_DIR.rglob("solution.npz"))
    if not candidates:
        raise FileNotFoundError("No P3.18 solution.npz found. Run p3.18.py or supply an output path.")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def plot_output(source, destination=None, start_step=230, end_step=360):
    source = Path(source)
    if start_step > end_step:
        raise ValueError("The first step must not exceed the last step.")
    with np.load(source) as data:
        if "steps" not in data:
            raise ValueError(
                "Output has no solver step numbers. Rerun p3.18.py with the updated "
                "TimeStepper. Snapshot indices cannot identify steps because output_times adds dumps."
            )
        times, steps = data["t"], data["steps"]
        if steps.shape != times.shape:
            raise ValueError("Expected one solver step number per saved time.")
        selected = np.flatnonzero((steps >= start_step) & (steps <= end_step))
        if not selected.size:
            raise ValueError(f"No dumped outputs in steps {start_step}--{end_step}.")
        densities = data["f_rho"] if "f_rho" in data else data["Q"][:, 0]
        nodes, cells = data["node_coords"], data["cell_nodes"]
        element_type = str(data["element_type"])
    if nodes.shape[0] != 2 or element_type != "hcube" or cells.shape[0] != 4:
        raise ValueError("Expected the 2D quadrilateral mesh saved by P3.18.")
    if densities.shape != (len(times), cells.shape[1]):
        raise ValueError("Expected one density per cell in every snapshot.")

    destination = Path(destination) if destination else source.parent / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    quads = cells[[0, 1, 3, 2]].T
    edges = np.stack((quads, np.roll(quads, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = nodes.T[edges[counts == 1]]
    triangles = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    used_nodes = nodes[:, np.unique(cells)]
    centers = nodes[:, cells].mean(axis=1)

    def format_domain(ax, title):
        ax.set(xlabel="$x$", ylabel="$y$", title=title, aspect="equal",
               xlim=(used_nodes[0].min(), used_nodes[0].max()),
               ylim=(used_nodes[1].min(), used_nodes[1].max()))
        ax.add_collection(LineCollection(boundary, colors="black", linewidths=0.8))

    records = []
    for index in selected:
        rho = densities[index]
        finite = np.isfinite(rho)
        nonpositive = finite & (rho <= 0)
        low = float(rho[finite].min()) if finite.any() else float("nan")
        high = float(rho[finite].max()) if finite.any() else float("nan")
        step, time = int(steps[index]), float(times[index])
        records.append((step, time, low, high, int((~finite).sum()), int(nonpositive.sum())))

        # Average finite cells at shared vertices; mask the two triangles of
        # each nonfinite cell. Use saved connectivity to preserve the solid step.
        weights = np.broadcast_to(np.where(finite, rho, 0.0), cells.shape).ravel()
        totals = np.bincount(cells.ravel(), weights=weights, minlength=nodes.shape[1])
        visits = np.bincount(cells[:, finite].ravel(), minlength=nodes.shape[1])
        nodal_rho = np.divide(totals, visits, out=np.zeros_like(totals), where=visits > 0)
        triangulation = mtri.Triangulation(nodes[0], nodes[1], triangles)
        triangulation.set_mask(np.tile(~finite, 2))

        fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
        if finite.any():
            plot_low, plot_high = low, high
            if high - low <= max(abs(low), abs(high), 1.0) * 1e-12:
                margin = max(abs(low), abs(high), 1.0) * 1e-6
                plot_low, plot_high = low - margin, high + margin
            filled = ax.tricontourf(triangulation, nodal_rho,
                                    levels=np.linspace(plot_low, plot_high, 41), cmap="viridis")
            fig.colorbar(filled, ax=ax, label=r"Density $\rho$")
        if (~finite).any():
            ax.add_collection(PolyCollection(nodes.T[quads[~finite]], facecolors="0.7",
                                             edgecolors="none", label="NaN/Inf density"))
        if nonpositive.any():
            ax.scatter(*centers[:, nonpositive], color="red", marker="x", s=12,
                       linewidths=0.6, label=r"$\rho \leq 0$", zorder=3)
        if (~finite).any() or nonpositive.any():
            ax.legend(loc="upper right", fontsize=8)
        format_domain(ax, f"P3.18: density, step {step}, t = {time:.8g}\n"
                      f"finite min/max = {low:.5g} / {high:.5g}; "
                      f"NaN/Inf cells = {(~finite).sum()}; nonpositive = {nonpositive.sum()}")
        path = destination / f"p3_18_density_step_{step:06d}.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        print(path)

    stats_path = destination / "density_stats.csv"
    with stats_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "time", "finite_rho_min", "finite_rho_max",
                         "nonfinite_cells", "nonpositive_cells"))
        writer.writerows(records)
    fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    ax.add_collection(LineCollection(nodes.T[edges], colors="0.35", linewidths=0.25))
    format_domain(ax, f"P3.18: mesh ({cells.shape[1]:,} cells)")
    fig.savefig(destination / "p3_18_mesh.png", dpi=300)
    plt.close(fig)
    print(f"Wrote {len(records)} density plots and {stats_path}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="P3.18 solution.npz")
    parser.add_argument("--output-dir", type=Path, help="Figure destination")
    parser.add_argument("--start-step", type=int, default=230)
    parser.add_argument("--end-step", type=int, default=360)
    args = parser.parse_args()
    try:
        source = args.input.resolve() if args.input else latest_output()
        plot_output(source, args.output_dir, args.start_step, args.end_step)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
