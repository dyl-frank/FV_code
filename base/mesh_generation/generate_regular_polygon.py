"""Driver: unstructured triangular mesh of a regular polygon (DistMesh).

    python generate_regular_polygon.py --num-sides 5 --refinement 2

Boundary label k is the k-th side of the polygon (counter-clockwise, starting at the top).
"""
import argparse

import numpy as np

import common
from distmesh import distance_to_polygon, generate_distmesh, uniform_size
from mesh import build_unstructured_mesh


def polygon_vertices(num_sides):
    """Closed list of vertices (num_sides + 1, 2) of the unit-radius regular polygon."""
    angles = np.linspace(0, 2 * np.pi, num_sides + 1) + np.pi / 2
    return np.column_stack([np.cos(angles), np.sin(angles)])


def make_side_labeler(vertices, tolerance=1e-6):
    """Boundary label function: side index (1-based) the face lies on."""
    sides = [vertices[k:k + 2] for k in range(len(vertices) - 1)]

    def label(face_coords):                       # face_coords: (2, nodes_per_face)
        for side_number, (start, end) in enumerate(sides, start=1):
            signed_area = ((face_coords[0] - start[0]) * (end[1] - start[1])
                           - (face_coords[1] - start[1]) * (end[0] - start[0]))
            if np.all(np.abs(signed_area) < tolerance):
                return side_number
        raise ValueError("boundary face does not lie on any polygon side")

    return label


def generate_regular_polygon_mesh(num_sides, refinement_level, seed=0):
    vertices = polygon_vertices(num_sides)
    edge_length = 0.25 / np.sqrt(2) ** refinement_level
    bounding_box = [vertices.min(axis=0), vertices.max(axis=0)]
    points, simplices = generate_distmesh(lambda p: distance_to_polygon(p, vertices), uniform_size,
                                          edge_length, bounding_box, vertices[:-1], seed=seed)
    return build_unstructured_mesh("simp", points.T, simplices.T, make_side_labeler(vertices))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-sides", type=int, default=3)
    parser.add_argument("--refinement", type=int, default=0, help="each level divides the edge length by sqrt(2)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None)
    parser.add_argument("--output-directory", default=None)
    arguments = parser.parse_args()

    mesh = generate_regular_polygon_mesh(arguments.num_sides, arguments.refinement, arguments.seed)
    name = arguments.name or f"polygon{arguments.num_sides}_ref{arguments.refinement}"
    file_path = common.output_path(name + ".npz", arguments.output_directory)
    mesh.save(file_path)
    print(f"{mesh} -> {file_path}")


if __name__ == "__main__":
    main()
