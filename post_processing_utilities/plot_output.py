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


def _load_fields(data):
    """{name: (nsnap, ncells) scalar or (nsnap, d, ncells) vector} from the file."""
    if "field_names" in data:
        return {str(name): data[f"f_{name}"] for name in data["field_names"]}
    Q, F = data["Q"], data["F"]                                          # older files
    return {f"{k}{v}": arr[:, v] for k, arr in (("Q", Q), ("F", F)) for v in range(arr.shape[1])}


def _cell_array(name, arr):
    """One snapshot of a field: scalar (ncells,) or vector (d, ncells) padded to 3 components."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        return _vtu_array(name, arr)
    vec = np.zeros((arr.shape[1], 3))
    vec[:, :arr.shape[0]] = arr.T
    return _vtu_array(name, vec, ncomp=3)


def write_vtk(file, out_dir=None):
    """Write one .vtu per snapshot plus solution.pvd (time series) for ParaView.

    Cell data is every labeled field the claw wrote (f_<name> keys: e.g. H, eta, h, v, ...);
    vectors are padded to 3 components. Older files without labeled fields fall back to
    Q0.., F0.. . Needs node_coords/cell_nodes in the file for the real mesh; otherwise
    falls back to a vertex cloud at the cell centers.
    """
    file = Path(file)
    data = np.load(file)
    t, x = data["t"], data["x"]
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

    fields = _load_fields(data)
    print("fields:", ", ".join(fields))
    pvd = ['<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n']
    for i, ti in enumerate(t):
        name = f"solution_{i:04d}.vtu"
        cell_data = "".join(_cell_array(name, arr[i]) for name, arr in fields.items())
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


def plot_solution(file, var=0, save=None, field=None):
    data = np.load(file)
    if field is not None:                                     # one labeled field, e.g. "eta"
        fields = _load_fields(data)
        if field not in fields:
            raise SystemExit(f"unknown field '{field}'; available: {', '.join(fields)}")
        t, x, arr = data["t"], data["x"], fields[field]
        if arr.ndim == 3:                                      # vector: plot its magnitude
            arr, field = np.linalg.norm(arr, axis=1), f"|{field}|"
        fig, ax = plt.subplots(figsize=(6, 4.5))
        if x.shape[0] == 1:
            order = np.argsort(x[0])
            for i, c in enumerate(plt.cm.viridis(np.linspace(0, 1, len(t)))):
                ax.plot(x[0][order], arr[i][order], color=c, label=f"t = {t[i]:.3g}")
            ax.set(xlabel="x", ylabel=field)
            ax.legend(fontsize=8)
        else:
            tc = ax.tricontourf(x[0], x[1], arr[-1], levels=30)
            fig.colorbar(tc, ax=ax)
            ax.set(xlabel="x", ylabel="y", title=f"{field} at t = {t[-1]:.3g}", aspect="equal")
        fig.tight_layout()
        fig.savefig(save, dpi=150) if save else plt.show()
        return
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
    ap.add_argument("--field", default=None, help="plot one labeled field (e.g. eta, H, v, q) instead of Q, F")
    ap.add_argument("--list", action="store_true", help="list the labeled fields in the file and exit")
    ap.add_argument("--vtk", action="store_true", help="write ParaView files (vtk/solution.pvd) instead of plotting")
    a = ap.parse_args()
    if a.list:
        print(", ".join(_load_fields(np.load(a.file))))
    elif a.vtk:
        write_vtk(a.file)
    else:
        plot_solution(a.file, a.var, a.save, a.field)
