"""DistMesh: unstructured simplex mesh generation from signed distance functions.

Consolidated port of the cfdedu_py ``distmesh`` package, keeping the N-dimensional
generator (which also covers 2D) and the distance/size functions it needs.
Original algorithm: Persson & Strang, "A Simple Mesh Generator in MATLAB",
SIAM Review 46(2), 2004. Copyright (C) 2004-2012 Per-Olof Persson.

Conventions: points are stored as rows ``(npoints, dim)`` and simplices as rows
``(nsimplices, dim + 1)`` with 0-based node numbers. Distance functions are
negative inside the domain. To use the result in ``mesh.py`` transpose:
``build_unstructured_mesh("simp", points.T, simplices.T)``.
"""
from itertools import combinations

import numpy as np
from scipy.spatial import Delaunay


# ====================================================================
# SIGNED DISTANCE FUNCTIONS (negative inside)
# ====================================================================
def distance_to_circle(points, center_x, center_y, radius):
    return np.sqrt((points[:, 0] - center_x) ** 2 + (points[:, 1] - center_y) ** 2) - radius


def distance_to_sphere(points, center_x, center_y, center_z, radius):
    return np.sqrt((points[:, 0] - center_x) ** 2 + (points[:, 1] - center_y) ** 2
                   + (points[:, 2] - center_z) ** 2) - radius


def distance_to_rectangle(points, x_min, x_max, y_min, y_max):
    """Approximate signed distance to a rectangle (exact inside, adequate for meshing)."""
    return -np.minimum.reduce([points[:, 1] - y_min, y_max - points[:, 1],
                               points[:, 0] - x_min, x_max - points[:, 0]])


def distance_to_box(points, lower, upper):
    """Approximate signed distance to the N-d box [lower, upper]."""
    points = np.asarray(points, dtype=float)
    return -np.minimum((points - np.asarray(lower)).min(axis=1), (np.asarray(upper) - points).min(axis=1))


def distance_to_polyline(points, polyline_vertices):
    """Distance from each point (npoints, 2) to each segment of a polyline
    (nvertices, 2). Returns an array (npoints, nvertices - 1)."""
    points = np.asarray(points, dtype=float)
    polyline_vertices = np.asarray(polyline_vertices, dtype=float)
    segment_starts = polyline_vertices[:-1][None, :, :]                   # (1, nsegments, 2)
    segment_vectors = (polyline_vertices[1:] - polyline_vertices[:-1])[None, :, :]
    offsets = points[:, None, :] - segment_starts                         # (npoints, nsegments, 2)
    projection = (segment_vectors * offsets).sum(axis=2)
    segment_length_squared = (segment_vectors * segment_vectors).sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = np.clip(np.where(segment_length_squared > 0, projection / segment_length_squared, 0.0), 0.0, 1.0)
    return np.sqrt(((offsets - fraction[:, :, None] * segment_vectors) ** 2).sum(axis=2))


def distance_to_polygon(points, polygon_vertices):
    """Signed distance to the polygon with the given vertices (closed: last == first)."""
    from matplotlib.path import Path
    points = np.asarray(points, dtype=float)
    polygon_vertices = np.asarray(polygon_vertices, dtype=float)
    distance = distance_to_polyline(points, polygon_vertices).min(axis=1)
    inside = Path(polygon_vertices).contains_points(points)
    return np.where(inside, -1.0, 1.0) * distance


def difference(distance_a, distance_b):
    """Region A with region B removed."""
    return np.maximum(distance_a, -distance_b)


def intersection(distance_a, distance_b):
    return np.maximum(distance_a, distance_b)


def union(distance_a, distance_b):
    return np.minimum(distance_a, distance_b)


def uniform_size(points, *args):
    """Uniform desired edge length function."""
    return np.ones(len(points))


# ====================================================================
# MESH GENERATOR
# ====================================================================
def generate_distmesh(distance_function, size_function, smallest_edge_length, bounding_box,
                      fixed_points=None, *distance_args, seed=None, max_iterations=2000):
    """N-D mesh generator using distance functions.

    distance_function : signed distance d(points), points of shape (npoints, dim)
    size_function : relative desired edge length h(points)
    smallest_edge_length : target edge length where ``size_function`` equals 1
    bounding_box : [[x_min, y_min, ...], [x_max, y_max, ...]]
    fixed_points : (nfixed, dim) nodes that must be part of the mesh
    seed : seed (or numpy Generator) of the random rejection step
    Returns (points, simplices).
    """
    rng = np.random.default_rng(seed)
    bounding_box = np.asarray(bounding_box, dtype=float)
    dim = bounding_box.shape[1]
    h = smallest_edge_length
    fixed_points = (np.zeros((0, dim)) if fixed_points is None or np.size(fixed_points) == 0
                    else np.asarray(fixed_points, dtype=float).reshape(-1, dim))
    nfixed = fixed_points.shape[0]

    movement_tolerance, retriangulation_tolerance = 0.001, 0.1
    edge_length_stretch = 1 + 0.4 / 2 ** (dim - 1)
    time_step = 0.1
    inside_tolerance = 1e-1 * h
    gradient_step = np.sqrt(np.finfo(float).eps) * h

    # 1. Initial point distribution in the bounding box
    axes = [np.arange(bounding_box[0, axis], bounding_box[1, axis] + 1e-10 * h, h) for axis in range(dim)]
    grid = np.meshgrid(*axes, indexing="ij")
    points = np.column_stack([coordinate.ravel(order="F") for coordinate in grid])

    # 2. Remove points outside the region, apply the rejection method for variable density
    points = points[distance_function(points, *distance_args) < inside_tolerance]
    relative_size = size_function(points)
    keep = rng.random(points.shape[0]) < relative_size.min() ** dim / relative_size ** dim
    points = np.vstack([fixed_points, points[keep]])
    npoints = points.shape[0]

    previous_points = np.inf
    local_edges = list(combinations(range(dim + 1), 2))
    simplices, edges = None, None
    for _ in range(max_iterations):
        # 3. Retriangulate by Delaunay if the points moved enough
        with np.errstate(invalid="ignore"):
            moved = np.max(np.linalg.norm(points - previous_points, axis=1)) > retriangulation_tolerance * h
        if moved:
            previous_points = points.copy()
            simplices = Delaunay(points).simplices
            centroids = sum(points[simplices[:, k]] for k in range(dim + 1)) / (dim + 1)
            simplices = simplices[distance_function(centroids, *distance_args) < -inside_tolerance]
            # 4. Describe each edge by a unique pair of nodes
            edges = np.vstack([simplices[:, list(pair)] for pair in local_edges])
            edges = np.unique(np.sort(edges, axis=1), axis=0)

        # 5. Move points according to the edge-length forces
        edge_vectors = points[edges[:, 0]] - points[edges[:, 1]]
        edge_lengths = np.linalg.norm(edge_vectors, axis=1)
        desired_lengths = size_function((points[edges[:, 0]] + points[edges[:, 1]]) / 2)
        desired_lengths = desired_lengths * edge_length_stretch * (
            (edge_lengths ** dim).sum() / (desired_lengths ** dim).sum()) ** (1 / dim)
        force_magnitude = np.maximum(desired_lengths - edge_lengths, 0)
        edge_forces = (force_magnitude / edge_lengths)[:, None] * edge_vectors
        displacement = np.zeros((npoints, dim))
        np.add.at(displacement, edges[:, 0], edge_forces)
        np.add.at(displacement, edges[:, 1], -edge_forces)
        displacement[:nfixed] = 0
        points = points + time_step * displacement

        # 6. Bring points that left the domain back to the boundary
        distance = distance_function(points, *distance_args)
        outside = distance > 0
        gradient = np.zeros((outside.sum(), dim))
        for axis in range(dim):
            shift = np.zeros(dim)
            shift[axis] = gradient_step
            gradient[:, axis] = (distance_function(points[outside] + shift, *distance_args)
                                 - distance[outside]) / gradient_step
        points[outside] = points[outside] - distance[outside][:, None] * gradient

        # 7. Terminate when the interior points have (almost) stopped moving
        interior = distance < -inside_tolerance
        if interior.any():
            largest_move = np.max(time_step * np.linalg.norm(displacement[interior], axis=1))
            if largest_move < movement_tolerance * h:
                break
    return points, simplices
