import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# VTK cell type and node order (our hcube nodes are binary-ordered, x fastest)
VTK_CELLS = {("hcube", 1): (3, [0, 1]), ("hcube", 2): (9, [0, 1, 3, 2]),
             ("hcube", 3): (12, [0, 1, 3, 2, 4, 5, 7, 6]),
             ("simp", 1): (3, [0, 1]), ("simp", 2): (5, [0, 1, 2]), ("simp", 3): (10, [0, 1, 2, 3])}


def _vtu_array(name, arr, dtype="Float64", ncomp=1):
    text = " ".join(f"{v:.10g}" for v in np.asarray(arr).ravel())
    return (f'<DataArray type="{dtype}" Name="{name}" NumberOfComponents="{ncomp}" format="ascii">'
            f"{text}</DataArray>\n")


def write_vtk(file, out_dir=None):
    """Write one .vtu per snapshot plus solution.pvd (time series) for ParaView.

    Cell data Q0.., F0.. on the real mesh (needs node_coords/cell_nodes in the file;
    otherwise falls back to a vertex cloud at the cell centers).
    """
    file = Path(file)
    data = np.load(file)
    t, x, Q, F = data["t"], data["x"], data["Q"], data["F"]
    out_dir = Path(out_dir) if out_dir else file.parent / "vtk"
    out_dir.mkdir(parents=True, exist_ok=True)
    dim, ncells = x.shape

    if "node_coords" in data:
        nodes, conn = data["node_coords"], data["cell_nodes"]            # (dim, nnodes), (npc, ncells)
        vtk_type, order = VTK_CELLS[(str(data["element_type"]), dim)]
        conn = conn[order].T                                             # (ncells, npc)
    else:
        nodes, conn, vtk_type = x, np.arange(ncells)[:, None], 1         # vertices
    npc = conn.shape[1]
    points = np.zeros((nodes.shape[1], 3))
    points[:, :dim] = nodes.T

    pvd = ['<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n']
    for i, ti in enumerate(t):
        name = f"solution_{i:04d}.vtu"
        cell_data = "".join(_vtu_array(f"{k}{v}", arr[i, v])
                            for k, arr in (("Q", Q), ("F", F)) for v in range(arr.shape[1]))
        (out_dir / name).write_text(
            '<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1">\n<UnstructuredGrid>\n'
            f'<Piece NumberOfPoints="{points.shape[0]}" NumberOfCells="{ncells}">\n'
            "<Points>\n" + _vtu_array("points", points, ncomp=3) + "</Points>\n<Cells>\n"
            + _vtu_array("connectivity", conn, "Int64")
            + _vtu_array("offsets", np.arange(1, ncells + 1) * npc, "Int64")
            + _vtu_array("types", np.full(ncells, vtk_type), "UInt8")
            + "</Cells>\n<CellData>\n" + cell_data + "</CellData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")
        pvd.append(f'<DataSet timestep="{ti:.10g}" file="{name}"/>\n')
    pvd.append("</Collection>\n</VTKFile>\n")
    (out_dir / "solution.pvd").write_text("".join(pvd))
    print(f"wrote {len(t)} snapshot(s) to {out_dir}/solution.pvd")


def plot_solution(file, var=0, save=None):
    data = np.load(file)
    t, x, Q, F = data["t"], data["x"], data["Q"], data["F"]   # Q, F: (nsnap, n_vars, ncells)
    dim = x.shape[0]

    if dim == 1:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
        order = np.argsort(x[0])
        colors = plt.cm.viridis(np.linspace(0, 1, len(t)))
        for i, c in enumerate(colors):
            axes[0].plot(x[0][order], Q[i, var][order], color=c, label=f"t = {t[i]:.3g}")
            axes[1].plot(x[0][order], F[i, var][order], color=c)
        axes[0].set(xlabel="x", ylabel=f"Q[{var}]", title="Solution")
        axes[1].set(xlabel="x", ylabel=f"F[{var}]", title="Flux / RHS")
        axes[0].legend(fontsize=8)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, arr, name in zip(axes, (Q, F), ("Q", "F")):
            tc = ax.tricontourf(x[0], x[1], arr[-1, var], levels=30)
            fig.colorbar(tc, ax=ax)
            ax.set(xlabel="x", ylabel="y", title=f"{name}[{var}] at t = {t[-1]:.3g}", aspect="equal")

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default="output/solution.npz", type=Path)
    ap.add_argument("--var", type=int, default=0)
    ap.add_argument("--save", default=None)
    ap.add_argument("--vtk", action="store_true", help="write ParaView files (vtk/solution.pvd) instead of plotting")
    a = ap.parse_args()
    if a.vtk:
        write_vtk(a.file)
    else:
        plot_solution(a.file, a.var, a.save)
