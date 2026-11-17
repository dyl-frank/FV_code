"""Driver: unstructured triangular mesh around a NACA 0012 airfoil (symmetric half-plane, DistMesh).

    python generate_naca0012.py --far-field 0 --refinement 1

--far-field selects the far-field circle: 0 -> radius 2, 1 -> radius 5, 2 -> radius 10
(centered at x = 0.5). Boundary labels: 1 = symmetry line (y = 0), 2 = airfoil, 3 = far field.
"""
import argparse

import numpy as np

import common
from distmesh import (difference, distance_to_circle, distance_to_polygon, distance_to_rectangle,
                      generate_distmesh, intersection)
from mesh import build_unstructured_mesh

FAR_FIELD_RADII = {0: 2.0, 1: 5.0, 2: 10.0}
CIRCLE_CENTER_X = 0.5
THICKNESS_PERCENT = 12
POLYGON_SEGMENT_TOLERANCE = 1e-4


def airfoil_coefficients():
    scale = 5 * (THICKNESS_PERCENT / 100)
    return scale * np.array([0.2969, -0.1260, -0.3516, 0.2843, -0.1036])


def airfoil_half_thickness(x):
    """Upper surface y(x) of the airfoil."""
    coefficients = airfoil_coefficients()
    polynomial = [coefficients[4], coefficients[3], coefficients[2], coefficients[1], 0]
    return coefficients[0] * np.sqrt(x) + np.polyval(polynomial, x)


def make_distance_function(far_field_radius):
    coefficients = airfoil_coefficients()
    polynomial = [coefficients[4], coefficients[3], coefficients[2], coefficients[1], 0]

    def distance_function(points):
        airfoil = (np.abs(points[:, 1]) - np.polyval(polynomial, points[:, 0])) ** 2 \
            - coefficients[0] ** 2 * points[:, 0]
        half_disk = intersection(
            distance_to_rectangle(points, CIRCLE_CENTER_X - far_field_radius, CIRCLE_CENTER_X + far_field_radius,
                                  0, far_field_radius),
            difference(distance_to_circle(points, CIRCLE_CENTER_X, 0, far_field_radius), airfoil))
        return half_disk

    return distance_function


def make_size_function(far_field_radius):
    leading_edge_size, trailing_edge_size, largest_size = 0.008, 0.03, 5.0
    station_x = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)

    def size_function(points):
        size = np.minimum(leading_edge_size + 0.1 * distance_to_circle(points, 0, 0, 0),
                          trailing_edge_size + 0.3 * distance_to_circle(points, 1, 0, 0))
        for x in station_x:
            size = np.minimum(size, 0.02 + 0.04 * np.abs(distance_to_polygon(points, np.array([[x, 0], [x, 1.1]]))))
        return np.minimum(size, largest_size)

    return size_function


def make_boundary_labeler(far_field_radius, tolerance=1e-4):
    def label(face_coords):                       # (2, nodes_per_face)
        if np.all(face_coords[1] < tolerance):
            return 1                              # symmetry line
        if np.all((face_coords[0] - CIRCLE_CENTER_X) ** 2 + face_coords[1] ** 2 > far_field_radius ** 2 - tolerance):
            return 3                              # far field
        return 2                                  # airfoil
    return label


def generate_naca0012_mesh(far_field, refinement_level, seed=0):
    radius = FAR_FIELD_RADII[far_field]
    edge_length = 0.05 / np.sqrt(2) ** refinement_level

    fixed = [[0, 0], [1, 0], [CIRCLE_CENTER_X - radius, 0], [CIRCLE_CENTER_X + radius, 0]]
    ntrailing = int(np.floor(0.1 / edge_length + 0.5))
    trailing_x = np.linspace(0.9, 1, ntrailing)
    fixed = np.vstack([fixed, np.column_stack([trailing_x, airfoil_half_thickness(trailing_x)])])
    _, first_occurrence = np.unique(fixed, axis=0, return_index=True)
    fixed = fixed[np.sort(first_occurrence)]

    bounding_box = [[CIRCLE_CENTER_X - radius, -0.5], [CIRCLE_CENTER_X + radius, radius]]
    points, simplices = generate_distmesh(make_distance_function(radius), make_size_function(radius),
                                          edge_length, bounding_box, fixed, seed=seed)
    return build_unstructured_mesh("simp", points.T, simplices.T, make_boundary_labeler(radius))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--far-field", type=int, choices=sorted(FAR_FIELD_RADII), default=0)
    parser.add_argument("--refinement", type=int, default=0, help="each level divides the edge length by sqrt(2)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None)
    parser.add_argument("--output-directory", default=None)
    arguments = parser.parse_args()

    mesh = generate_naca0012_mesh(arguments.far_field, arguments.refinement, arguments.seed)
    name = arguments.name or f"naca0012_farfield{arguments.far_field}_ref{arguments.refinement}"
    file_path = common.output_path(name + ".npz", arguments.output_directory)
    mesh.save(file_path)
    print(f"{mesh} -> {file_path}")


if __name__ == "__main__":
    main()
