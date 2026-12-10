"""Plot density contours at T/4, T/2, 3T/4, and T for P3.17."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    with np.load(folder / "output" / "solution.npz") as data:
        coordinates = data["x"]
        times = data["t"]
        density = data["f_rho"]

    final_time = times[-1]
    targets = final_time * np.array([0.25, 0.5, 0.75, 1.0])
    indices = []
    for target in targets:
        matches = np.flatnonzero(np.isclose(times, target, rtol=1e-9, atol=1e-12))
        if not matches.size:
            raise ValueError(f"No saved density snapshot at t = {target:g}.")
        indices.append(matches[0])

    # Cartesian cells are stored with the x-coordinate varying fastest.
    grid_shape = tuple(len(np.unique(axis)) for axis in coordinates)
    x, y = (axis.reshape(grid_shape, order="F") for axis in coordinates)
    profiles = density[indices]
    levels = np.linspace(profiles.min(), profiles.max(), 31)

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 9), sharex=True, sharey=True,
        constrained_layout=True,
    )
    labels = [r"T/4", r"T/2", r"3T/4", r"T"]
    for ax, rho, target, label in zip(axes.flat, profiles, targets, labels):
        contours = ax.contourf(
            x, y, rho.reshape(grid_shape, order="F"),
            levels=levels, cmap="viridis",
        )
        ax.set_title(rf"$t = {label} = {target:g}$")
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_aspect("equal")

    fig.suptitle(rf"P3.17: Density contours ($T = {final_time:g}$)")
    fig.colorbar(contours, ax=axes.ravel().tolist(), label=r"Density $\rho$",
                 shrink=0.9)
    fig.savefig(folder / "density_contours.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
