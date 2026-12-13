"""Part 3 TS2 visualizations adapted from part2/make_report.py.

    python post_processing_utilities/part3/plot_ts2.py
    python post_processing_utilities/part3/plot_ts2.py T15 T17 T18
    python post_processing_utilities/part3/plot_ts2.py --source drivers

Only reads saved data; never runs simulations. Defaults to Part 2's mesh levels in the p=2 refinement caches. Driver snapshots
are an explicit alternative and may use different, coarser meshes.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np

import ts2_refinement as study

TESTS = study.DEST.parent
FIGURES = study.DEST / "figures"


def snapshot_times(name):
    """Use Part 2's requested physical times directly."""
    return np.asarray(study.cases.TS2[name][2], dtype=float)


def snapshot_indices(name, times):
    """Match requested physical times exactly to roundoff; never substitute."""
    indices = []
    for target in snapshot_times(name):
        matches = np.flatnonzero(np.isclose(times, target, rtol=1e-10, atol=1e-12))
        indices.append(int(matches[0]) if len(matches) else None)
    return indices


def color_map(name):
    """Same palettes as part2/make_report.py::ts2_all."""
    return "RdBu_r" if name == "T5" else "viridis"


def to_grid(x, values):
    """Map coordinates to a uniform grid, preserving the T18 cutout as holes."""
    xs, ix = np.unique(np.round(x[0], 10), return_inverse=True)
    ys, iy = np.unique(np.round(x[1], 10), return_inverse=True)
    grid = np.full((ys.size, xs.size), np.nan)
    grid[iy, ix] = values
    return xs, ys, np.ma.masked_invalid(grid)


def field(name, rho, x):
    if name == "T11":
        bed_depth, _ = study.cases.bathymetry(x[0])
        return rho / 9.812 - bed_depth
    return rho / 9.8 if name == "T12" else rho


def field_label(name):
    return {"T5": "$q$", "T11": r"$\eta$", "T12": r"$\eta$"}.get(name, r"$\rho$")


def read_refinement(name, data_dir, levels=None):
    runs = []
    for path in sorted(data_dir.glob(f"{name}_n*.npz")):
        if levels is not None and int(path.stem.rsplit("n", 1)[1]) not in levels:
            continue
        with np.load(path) as data:
            if str(data["settings"]) != json.dumps(study.SETTINGS, sort_keys=True):
                raise ValueError(f"Incompatible method settings: {path}")
            x = data["x"]
            if "plot_rho" in data.files:
                rho, times = data["plot_rho"], data["plot_t"]
            else:
                # Older study files have only final density, despite multiple J times.
                rho, times = data["Q"], data["t"][-1:]
            velocity = data["plot_velocity"] if "plot_velocity" in data.files else None
            runs.append(dict(n=int(data["n"]), x=x, t=times, values=field(name, rho, x),
                             velocity=velocity, source=str(path.resolve()),
                             cells=x.shape[1], scope="history" if len(times) > 1 else "final only"))
    return sorted(runs, key=lambda run: run["n"])


def read_driver(name, tests_dir):
    path = tests_dir / f"P3.{name[1:]}" / "output" / "solution.npz"
    if not path.is_file():
        return []
    with np.load(path) as data:
        x, times = data["x"], data["t"]
        matched = [k for k in snapshot_indices(name, times) if k is not None]
        # Retain endpoints for final-state comparisons as well as requested snapshots.
        indices = np.unique([0, len(times) - 1] + matched)
        if name == "T5":
            key = "f_q"
        else:
            key = "f_rho"
        rho = data[key][indices] if key in data.files else data["Q"][indices, 0]
        velocity = None
        if name == "T11":
            if "f_v" in data.files:
                velocity = data["f_v"][indices, 0]
            else:
                velocity = data["Q"][indices, 1] / rho
        # Use the output's free surface when available, including its actual bed.
        values = (data["f_eta"][indices] if name in ("T11", "T12") and "f_eta" in data.files
                  else field(name, rho, x))
        if x.shape[0] == 1:
            n = x.shape[1]
        elif name == "T18":
            ys = np.unique(np.round(x[1], 10))
            n = int(round(1.0 / np.median(np.diff(ys))))
        else:
            n = np.unique(np.round(x[0], 10)).size
    return [dict(n=n, x=x, t=times[indices], values=values, velocity=velocity,
                 source=str(path.resolve()), cells=x.shape[1], scope="driver snapshots")]


def limits(values, symmetric=False):
    low, high = min(float(v.min()) for v in values), max(float(v.max()) for v in values)
    if symmetric:
        high = max(abs(low), abs(high))
        low = -high
    if low == high:
        margin = max(abs(low), 1.0) * 1e-6
        low, high = low - margin, high + margin
    return low, high


def image(ax, x, values, low, high, cmap, contours=0):
    xs, ys, grid = to_grid(x, values)
    hx, hy = np.median(np.diff(xs)), np.median(np.diff(ys))
    extent = (xs[0] - hx / 2, xs[-1] + hx / 2, ys[0] - hy / 2, ys[-1] + hy / 2)
    im = ax.imshow(grid, origin="lower", extent=extent, vmin=low, vmax=high,
                   cmap=cmap, interpolation="nearest", aspect="equal")
    if contours and values.min() != values.max():
        ax.contour(xs, ys, grid, levels=np.linspace(low, high, contours),
                   colors="k", linewidths=0.35)
    ax.set(xlabel="$x_1$", ylabel="$x_2$")
    return im


def savefig(fig, destination, stem):
    for ext in ("pdf", "png"):
        fig.savefig(destination / f"{stem}.{ext}", dpi=250)
    plt.close(fig)


def mesh_label(name, run):
    return study.mesh_label(name, run["n"], latex=True)


def line_levels(name, runs, destination, stem=None):
    if name == "T15":
        fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), layout="constrained")
        for run, color in zip(runs, plt.cm.viridis(np.linspace(.85, .15, len(runs)))):
            order = np.argsort(run["x"][0])
            for ax in axes:
                ax.plot(run["x"][0, order], run["values"][-1, order], color=color,
                        label=f"n = {run['n']}, t = {run['t'][-1]:g}", lw=.9)
        axes[0].set(title="T15: p=2 Shu–Osher density", ylabel=r"$\rho$", xlim=(-5, 5))
        axes[1].set(title="Entropy waves behind the shock", xlabel="$x$", ylabel=r"$\rho$",
                    xlim=(0, 2.6), ylim=(2.5, 5.0))
        axes[0].legend(fontsize=8, ncols=2)
    else:
        have_velocity = any(run["velocity"] is not None for run in runs)
        fig, axes = plt.subplots(1, 3 if have_velocity else 2,
                                 figsize=(11, 3.3), layout="constrained")
        for run, color in zip(runs, plt.cm.viridis(np.linspace(.85, .15, len(runs)))):
            order = np.argsort(run["x"][0])
            x, eta = run["x"][0, order], run["values"][-1, order]
            axes[0].plot(x, eta, color=color, label=f"n = {run['n']}, t = {run['t'][-1]:g}")
            axes[-1].plot(x, eta, color=color)
            if have_velocity and run["velocity"] is not None:
                axes[1].plot(x, run["velocity"][-1, order], color=color,
                             label=f"n = {run['n']}")
        axes[0].set(title="T11: p=2 free surface", ylabel=r"$\eta$")
        axes[0].legend(fontsize=8)
        axes[-1].set(title="Bump-wave region", ylabel=r"$\eta$", xlim=(1.3, 1.7))
        if have_velocity:
            axes[1].set(title="Saved velocity", ylabel="$v$")
            axes[1].legend(fontsize=8)
        for ax in axes:
            ax.set_xlabel("$x$")
    for ax in axes:
        ax.grid(alpha=.3)
    savefig(fig, destination, stem or f"{name}_levels")


def missing_panel(ax, target, three_d=False):
    message = f"No saved snapshot at t = {target:g}"
    if three_d:
        ax.text2D(.5, .5, message, transform=ax.transAxes, ha="center", va="center", wrap=True)
    else:
        ax.text(.5, .5, message, transform=ax.transAxes, ha="center", va="center", wrap=True)
    ax.set_axis_off()


def line_snapshots(name, run, destination):
    targets, indices = snapshot_times(name), snapshot_indices(name, run["t"])
    fig, axes = plt.subplots(1, len(targets), figsize=(6 * len(targets), 4),
                             squeeze=False, layout="constrained", sharex=True, sharey=True)
    order = np.argsort(run["x"][0])
    for ax, target, k in zip(axes.flat, targets, indices):
        if k is None:
            missing_panel(ax, target)
            continue
        ax.plot(run["x"][0, order], run["values"][k, order], color=plt.cm.viridis(.15))
        ax.set(xlabel="$x$", ylabel=field_label(name), title=f"t = {target:g}")
        ax.grid(alpha=.3)
    fig.suptitle(f"{name}: p=2 {field_label(name)}, {mesh_label(name, run)}")
    savefig(fig, destination, f"{name}_snapshot")


def fields_2d(name, run, destination):
    targets, indices = snapshot_times(name), snapshot_indices(name, run["t"])
    columns = 1 if name in ("T5", "T18") else 2
    rows = (len(targets) + columns - 1) // columns
    three_d = name == "T12"
    size = (12, 9) if three_d else (6 if name == "T18" else 4.5 * columns,
                                    (2.5 if name == "T18" else 4.1) * rows)
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False,
                             subplot_kw={"projection": "3d"} if three_d else {}, layout="constrained")
    available = [run["values"][k] for k in indices if k is not None]
    low, high = limits(available) if available else (0.0, 1.0)
    cmap, norm = color_map(name), Normalize(low, high)
    contour_levels = np.linspace(low, high, 31)
    floor = low - .15 * (high - low)
    for ax, target, k in zip(axes.flat, targets, indices):
        if k is None:
            missing_panel(ax, target, three_d)
            continue
        values = run["values"][k]
        if three_d:
            xs, ys, grid = to_grid(run["x"], values)
            X, Y = np.meshgrid(xs, ys)
            ax.plot_surface(X, Y, grid, cmap=cmap, norm=norm, rcount=100, ccount=100,
                            linewidth=0, antialiased=True, rasterized=True)
            ax.contourf(X, Y, grid, zdir="z", offset=floor, levels=contour_levels,
                        cmap=cmap, norm=norm)
            ax.set(xlabel="$x_1$", ylabel="$x_2$", zlabel=r"Wave height $\eta$", zlim=(floor, high))
            ax.set_box_aspect((1, 1, .5))
            ax.view_init(elev=30, azim=-60)
        else:
            image(ax, run["x"], values, low, high, cmap,
                  30 if name == "T18" else 24 if name == "T17" else 0)
        ax.set_title(f"t = {target:g}")
    for ax in list(axes.flat)[len(targets):]:
        ax.set_axis_off()
    fig.suptitle(f"{name}: p=2 {field_label(name)}, {mesh_label(name, run)}")
    if available:
        shown = [ax for ax, k in zip(axes.flat, indices) if k is not None]
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=shown, label=field_label(name), shrink=.8)
    savefig(fig, destination, f"{name}_snapshot")


def levels_2d(name, runs, destination):
    columns = min(2 if name == "T18" else 4, len(runs))
    rows = (len(runs) + columns - 1) // columns
    size = (3.8 * columns, 1.9 * rows + .35) if name == "T18" else (3.4 * columns, 3.3 * rows)
    fig, axes = plt.subplots(rows, columns, figsize=size,
                             squeeze=False, layout="constrained")
    # Part 2's mesh comparisons use the finest final field's color range.
    low, high = limits([runs[-1]["values"][-1]])
    for ax, run in zip(axes.flat, runs):
        im = image(ax, run["x"], run["values"][-1], low, high,
                   color_map(name),
                   30 if name == "T18" else 24 if name == "T17" else 0)
        ax.set_title(f"{mesh_label(name, run)}, t = {run['t'][-1]:g}")
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")
    fig.suptitle(f"{name}: p=2 mesh comparison, {field_label(name)}")
    fig.colorbar(im, ax=list(axes.flat)[:len(runs)], label=field_label(name), shrink=.8)
    savefig(fig, destination, f"{name}_levels")


def diagonal_cuts(name, runs, destination):
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    for run, color in zip(runs, plt.cm.viridis(np.linspace(.85, .15, len(runs)))):
        xs, ys, grid = to_grid(run["x"], run["values"][-1])
        if xs.shape != ys.shape or not np.allclose(xs, ys):
            raise ValueError(f"{name}: diagonal cuts require matching x/y coordinates")
        ax.plot(xs, np.diag(grid), color=color,
                label=f"{mesh_label(name, run)}, t = {run['t'][-1]:g}")
    ax.set(xlabel="$x_1=x_2$", ylabel=field_label(name), title=f"{name}: p=2 diagonal cut")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    savefig(fig, destination, f"{name}_cut")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="T5 T11 T12 T15 T17 T18 T19; default: all")
    parser.add_argument("--levels", type=int, nargs="+", help="override Part 2 mesh levels")
    parser.add_argument("--require-complete", action="store_true", help="fail if a mesh or requested snapshot is missing")
    parser.add_argument("--source", choices=("refinement", "drivers"), default="refinement")
    parser.add_argument("--data-dir", type=Path, default=study.DATA)
    parser.add_argument("--tests-dir", type=Path, default=TESTS)
    parser.add_argument("--output-dir", type=Path, help="default: refinement/figures/<source>")
    args = parser.parse_args()
    unknown = set(args.cases) - study.cases.TS2.keys()
    if unknown:
        parser.error(f"Unknown TS2 cases: {', '.join(sorted(unknown))}")
    names = list(dict.fromkeys(args.cases)) or list(study.cases.TS2)
    destination = args.output_dir or FIGURES / args.source
    destination.mkdir(parents=True, exist_ok=True)
    manifest, missing = [], []
    for name in names:
        levels = args.levels or study.DEFAULT_LEVELS[name]
        runs = read_refinement(name, args.data_dir, levels) if args.source == "refinement" else read_driver(name, args.tests_dir)
        if not runs:
            print(f"MISSING {name}: no {args.source} data")
            missing.append(name)
            continue
        if args.require_complete:
            absent = set(levels) - {run["n"] for run in runs} if args.source == "refinement" else set()
            if absent:
                raise ValueError(f"{name}: missing configured meshes {sorted(absent)}")
            for run in runs:
                if any(k is None for k in snapshot_indices(name, run["t"])):
                    raise ValueError(f"{name} n={run['n']}: missing requested snapshots; rerun the study")
        for run in runs:
            if run["values"].shape != (len(run["t"]), run["cells"]) or not np.isfinite(run["values"]).all():
                raise ValueError(f"Invalid plotting fields in {run['source']}")
            manifest.append(dict(test=name, source_kind=args.source, source=run["source"],
                                 mesh=study.mesh_label(name, run["n"]), cells=run["cells"],
                                 final_time=float(run["t"][-1]), available_snapshots=len(run["t"]),
                                 snapshot_scope=run["scope"], velocity_available=run["velocity"] is not None,
                                 finest_available=run is runs[-1],
                                 requested_snapshot_times=";".join(f"{t:g}" for t in snapshot_times(name)),
                                 missing_snapshot_times=";".join(f"{t:g}" for t, k in zip(
                                     snapshot_times(name), snapshot_indices(name, run["t"])) if k is None)))
        if name in ("T11", "T15"):
            line_levels(name, runs, destination, stem=f"{name}_snapshot")
            if len(runs) > 1:
                line_levels(name, runs, destination)
        else:
            fields_2d(name, runs[-1], destination)
            if len(runs) > 1:
                levels_2d(name, runs, destination)
            if name in ("T12", "T17", "T19"):
                diagonal_cuts(name, runs, destination)
        fine = runs[-1]
        missing_times = [f"{t:g}" for t, k in zip(snapshot_times(name), snapshot_indices(name, fine["t"]))
                         if k is None]
        if missing_times:
            print(f"  MISSING {name} snapshot times: {', '.join(missing_times)}; "
                  "panels are marked unavailable, with no time substitution")
        print(f"done {name}: finest available {study.mesh_label(name, fine['n'])}, "
              f"{fine['cells']} cells, t={fine['t'][-1]:g}, {fine['scope']}")
        if name == "T11" and fine["velocity"] is None:
            print("  T11 velocity omitted: this cache contains density only")
    if manifest:
        suffix = "_" + "_".join(names) if args.cases else ""
        with (destination / f"plot_sources{suffix}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
    return int(bool(missing) and (bool(args.cases) or args.require_complete))


if __name__ == "__main__":
    raise SystemExit(main())
