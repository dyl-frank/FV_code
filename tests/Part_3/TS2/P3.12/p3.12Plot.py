from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
with np.load(folder / "output" / "solution.npz") as data:
    # Infer the plotting mesh from the saved output, including future refinements.
    xs, ix = np.unique(data["x"][0], return_inverse=True)
    ys, iy = np.unique(data["x"][1], return_inverse=True)
    X, Y = np.meshgrid(xs, ys)
    eta = np.full(X.shape, np.nan)
    eta[iy, ix] = data["f_eta"][-1]
    final_time = data["t"][-1]

zmin = eta.min()
zmax = eta.max()
floor = zmin - 0.15 * max(zmax - zmin, 1.0)
levels = np.linspace(zmin, zmax, 31)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

surface = ax.plot_surface(
    X, Y, eta,
    cmap="viridis",
    vmin=zmin,
    vmax=zmax,
    rcount=150,
    ccount=150,
    linewidth=0,
    antialiased=True,
)

ax.contour(
    X, Y, eta,
    levels=levels,
    zdir="z",
    offset=floor,
    cmap="viridis",
    vmin=zmin,
    vmax=zmax,
)

ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")
ax.set_zlabel(r"Wave height $\eta$")
ax.set_title(f"P3.12: Water surface at t = {final_time:g}")
ax.set_zlim(floor, zmax)
ax.set_box_aspect((1, 1, 0.5))
ax.view_init(elev=30, azim=-60)

fig.colorbar(
    surface, ax=ax,
    label=r"Wave height $\eta$",
    shrink=0.65,
    pad=0.1,
)

fig.savefig("wave_height_3d.png", dpi=300, bbox_inches="tight")
plt.show()
