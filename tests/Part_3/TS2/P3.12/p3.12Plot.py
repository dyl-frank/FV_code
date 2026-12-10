import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from mesh import build_cartesian_mesh

mesh = build_cartesian_mesh([
    np.linspace(0, 50, 401),
    np.linspace(0, 50, 401),
])

folder = Path(__file__).resolve().parent
with np.load(Path("./output/solution.npz")) as data:
    X = mesh.to_grid(data["x"][0])
    Y = mesh.to_grid(data["x"][1])
    eta = mesh.to_grid(data["f_eta"][-1])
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