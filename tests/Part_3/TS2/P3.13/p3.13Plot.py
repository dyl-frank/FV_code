"""Plot nozzle area and final-time density from the saved P3.13 results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    throat_areas = [0.5, 1.0, 1.5]

    fig_area, ax_area = plt.subplots(figsize=(8, 5))
    fig_rho, ax_rho = plt.subplots(figsize=(8, 5))

    for mu in throat_areas:
        solution = folder / f"output.MU.{mu:.1f}" / "solution.npz"
        with np.load(solution) as data:
            x = data["x"][0]
            rho = data["f_rho"][-1]
            final_time = data["t"][-1]
            x_area = np.linspace(data["node_coords"].min(),
                                 data["node_coords"].max(), 501)

        # Same parabolic nozzle area as in p3.13.py (equation 58).
        area = 3.0 + 4.0 * (mu - 3.0) * (x_area / 10.0) * (1.0 - x_area / 10.0)
        ax_area.plot(x_area, area, label=rf"$\mu = {mu:.1f}$")
        ax_rho.plot(x, rho, label=rf"$\mu = {mu:.1f}$, $t = {final_time:g}$")

    ax_area.set_xlabel(r"$x$")
    ax_area.set_ylabel(r"$A(x)$")
    ax_area.set_title("P3.13: Nozzle area")

    ax_rho.set_xlabel(r"$x$")
    ax_rho.set_ylabel(r"$\rho(x,t)$")
    ax_rho.set_title("P3.13: Density at the final saved time")

    for fig, ax, filename in (
        (fig_area, ax_area, "nozzle_area.png"),
        (fig_rho, ax_rho, "density.png"),
    ):
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=300)

    plt.show()


if __name__ == "__main__":
    main()
