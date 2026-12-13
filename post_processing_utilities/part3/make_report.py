"""Generate TS1 figures and CSV/LaTeX summaries from run.py's compact data.

    python post_processing_utilities/part3/make_report.py [T1 T2 ...]
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cases


def to_grid(x, values):
    """Map cell-center coordinates to a grid without assuming storage order."""
    xs, ix = np.unique(x[0], return_inverse=True)
    ys, iy = np.unique(x[1], return_inverse=True)
    grid = np.full((len(ys), len(xs)), np.nan)
    grid[iy, ix] = values
    return xs, ys, np.ma.masked_invalid(grid)


def plot_case(name, x, times, values):
    label = cases.TS1[name][2]
    if x.shape[0] == 1:
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        order = np.argsort(x[0])
        for t, profile in zip(times, values):
            ax.plot(x[0, order], profile[order], label=f"t = {t:g}")
        ax.set(xlabel="$x$", ylabel=label, title=f"{name}: saved solution profiles")
        ax.legend()
        ax.grid(alpha=0.3)
    else:
        # Only use saved snapshots; panel titles give the actual stored times.
        plot_times, profiles = times[1:], values[1:]
        if not len(plot_times):
            plot_times, profiles = times, values
        columns = min(2, len(plot_times))
        rows = (len(plot_times) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.5 * rows),
                                 squeeze=False, layout="constrained", sharex=True, sharey=True)
        low, high = profiles.min(), profiles.max()
        if low == high:
            margin = max(abs(float(low)), 1.0) * 1e-6
            low, high = low - margin, high + margin
        levels = np.linspace(low, high, 31)
        for ax, t, profile in zip(axes.flat, plot_times, profiles):
            xs, ys, grid = to_grid(x, profile)
            contour = ax.contourf(xs, ys, grid, levels=levels, cmap="viridis")
            ax.set(xlabel="$x$", ylabel="$y$", title=f"t = {t:g}", aspect="equal")
        for ax in list(axes.flat)[len(plot_times):]:
            ax.set_visible(False)
        fig.colorbar(contour, ax=list(axes.flat)[:len(plot_times)], label=label)
        fig.suptitle(f"{name}: saved solution contours")
    fig.savefig(cases.FIG / f"{name}_snapshots.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="TS1 case names, e.g. T1 T14")
    args = parser.parse_args()
    for folder in (cases.FIG, cases.TAB):
        folder.mkdir(parents=True, exist_ok=True)
    summary = []
    missing = False
    for name in cases.selected(args.cases):
        path = cases.DATA / f"ts1_{name}.npz"
        if not path.exists():
            print(f"MISSING {name}: run run.py after generating the simulation output")
            missing = True
            continue
        with np.load(path) as data:
            x, times, values = data["x"], data["t"], data["values"]
        plot_case(name, x, times, values)
        summary.append([name, cases.TS1[name][1], x.shape[1], float(times[-1]),
                        float(values[-1].min()), float(values[-1].max())])
        print(f"done {name}")
    if summary:
        # Names reflect selections so partial reports do not replace the full summary.
        suffix = "_" + "_".join(args.cases) if args.cases else ""
        stem = f"ts1_summary{suffix}"
        with (cases.TAB / f"{stem}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case", "field", "cells", "final_time", "minimum", "maximum"])
            writer.writerows(summary)
        lines = [r"\begin{tabular}{llrrrr}", r"\hline",
                 r"Case & Field & Cells & $T$ & Minimum & Maximum \\", r"\hline"]
        for name, field, n, t, low, high in summary:
            lines.append(f"{name} & {field} & {n} & {t:.6g} & {low:.6g} & {high:.6g}" + r" \\")
        lines += [r"\hline", r"\end{tabular}"]
        (cases.TAB / f"{stem}.tex").write_text("\n".join(lines) + "\n")
    return int(bool(args.cases) and missing)


if __name__ == "__main__":
    raise SystemExit(main())
