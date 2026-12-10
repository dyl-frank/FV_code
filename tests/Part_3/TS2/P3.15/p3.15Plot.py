"""Plot the final saved Shu-Osher density profile against x."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    with np.load(folder / "output" / "solution.npz") as data:
        x = data["x"][0]
        final_time = data["t"][-1]
        density = data["f_rho"][-1]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, density, label=f"t = {final_time:g}")

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\rho(x,t)$")
    ax.set_title("P3.15: Shu-Osher density")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(folder / "density.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
