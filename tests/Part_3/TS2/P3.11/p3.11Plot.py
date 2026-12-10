from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent

with np.load(folder / "output" / "solution.npz") as data:
    x = data["x"][0]
    times = data["t"]
    eta = data["f_eta"]
    h = data["f_h"]
    b = -h
    surface = eta + h + b

fig, ax = plt.subplots(figsize=(8, 5))

for i, t in enumerate(times):
    ax.plot(x, surface[i], label=f"t = {t:g}")

# Bed elevation is independent of time.
#ax.plot(x, b[0], "k--", label="Bed elevation")

ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$\eta + h + b$")
ax.set_title("P3.11: Water surface and bed elevation")
ax.legend()
ax.set_ylim(0.95, 1.3)
#ax.grid(True, alpha=0.3)
fig.tight_layout()

fig.savefig(folder / "water_surface.png", dpi=300)
plt.close()