"""Driver: convert pre-generated cfdedu ``.mat`` triangle meshes (e.g. the Notre Dame logo,
``nd0-simp-nref{0,1,2}p1.mat``) to the ``.npz`` format used by ``mesh.load_mesh``.

    python convert_cfdedu_mesh.py ../../cfdedu_py/mesh/meshes/nd0-simp-nref*.mat

cfdedu files hold 1-based connectivity and one label per (local face, cell) with NaN on
interior faces. The labels are kept; they are re-attached to the faces of ``mesh.Mesh`` by
matching the nodes of each face, because cfdedu numbers the local faces of a simplex
differently (its face f is opposite local node f + 1, the last face opposite node 0).

Notre Dame logo (domain approx. [0.025, 0.975] x [-0.875, -0.025], area 0.517) labels:
  1 = short straight segment on the bottom edge (y = -0.875, x in [0.205, 0.458])
  2 = short straight segment on the top edge    (y = -0.025, x in [0.598, 0.847])
  3 = all remaining boundary (the logo outline)
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import common
from mesh import Mesh, local_face_nodes, remove_unused_nodes


def cfdedu_simplex_face_nodes(dim):
    """Local nodes on each local face of a cfdedu (linear) simplex, shape (dim, dim + 1)."""
    all_nodes = np.arange(dim + 1)
    return np.array([np.delete(all_nodes, (face + 1) % (dim + 1)) for face in range(dim + 1)]).T


def read_cfdedu_simplex_mesh(file_path) -> Mesh:
    data = loadmat(file_path, squeeze_me=True)
    node_coords, cell_nodes = remove_unused_nodes(np.asarray(data["xcg"], dtype=float),
                                                  np.asarray(data["e2vcg"]).astype(int) - 1)
    cfdedu_labels = np.asarray(data["e2bnd"], dtype=float)
    dim = node_coords.shape[0]

    # Label of each boundary face, keyed by its sorted global node numbers
    cfdedu_faces = cfdedu_simplex_face_nodes(dim)
    label_of_face = {}
    for face, cell in np.argwhere(~np.isnan(cfdedu_labels)):
        label_of_face[tuple(sorted(cell_nodes[cfdedu_faces[:, face], cell]))] = int(cfdedu_labels[face, cell])

    mesh = Mesh("simp", node_coords, cell_nodes)
    face_nodes = local_face_nodes("simp", dim)
    boundary_labels = -np.ones((mesh.nfaces, mesh.ncells), dtype=int)
    for face, cell in np.argwhere(mesh.neighbor_cell < 0):
        boundary_labels[face, cell] = label_of_face[tuple(sorted(cell_nodes[face_nodes[:, face], cell]))]
    mesh.boundary_labels = boundary_labels
    return mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mat_files", nargs="+", help="cfdedu .mat mesh files (simplex, linear)")
    parser.add_argument("--output-directory", default=None)
    arguments = parser.parse_args()

    for mat_file in arguments.mat_files:
        mesh = read_cfdedu_simplex_mesh(mat_file)
        file_path = common.output_path(Path(mat_file).stem + ".npz", arguments.output_directory)
        mesh.save(file_path)
        print(f"{mesh}  labels {np.unique(mesh.boundary_labels[mesh.boundary_labels >= 0])} -> {file_path}")


if __name__ == "__main__":
    main()
