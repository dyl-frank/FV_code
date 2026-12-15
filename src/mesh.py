"""N-dimensional cell-centered finite volume meshes.

Merged and consolidated from the former ``cfdedu_py/mesh`` package. Only what a
finite volume code needs is kept: geometry of the cells and faces, face
connectivity, and boundary labels. The discontinuous-Galerkin machinery of
cfdedu (basis functions, master elements, transformation tensors, ghost-cell
meshes) was dropped.

Conventions
-----------
* All index arrays are 0-based; ``-1`` means "none".
* Component/space ordering follows the README: ``(dim, ...)`` for vectors.
* Cells are numbered with a single flat index. For Cartesian meshes the first
  coordinate direction varies fastest (Fortran order), see ``Mesh.to_grid``.
* Supported (affine, linear) cell types:
    "hcube" : line / quadrilateral / hexahedron / ... (2**dim nodes)
    "simp"  : line / triangle / tetrahedron / ...    (dim + 1 nodes)
  Local node numbering of "hcube": local node k sits at the corner whose bit i
  (``(k >> i) & 1``) selects the lower (0) or upper (1) side in direction i.
* Local face numbering:
    "hcube" : face f has axis ``f % dim``; faces ``0..dim-1`` are the lower
              sides, ``dim..2*dim-1`` the upper sides (so in 1D: 0 = left,
              1 = right).
    "simp"  : face f is the face opposite local node f.

Mesh attributes (``nfaces`` = faces per cell, ``ncells`` = number of cells)
---------------------------------------------------------------------------
    dim, element_type, ncells, nnodes, nfaces
    node_coords        (dim, nnodes)               node positions
    cell_nodes         (nodes_per_cell, ncells)    node numbers of each cell
    face_nodes         (nodes_per_face, nfaces)    local nodes on each local face
    cell_centers       (dim, ncells)               centroids
    cell_volumes       (ncells,)                   length / area / volume
    cell_widths        (dim, ncells)               length scale per direction
    face_centers       (dim, nfaces, ncells)
    face_normals       (dim, nfaces, ncells)       unit outward normals
    face_areas         (nfaces, ncells)            length of face (1 in 1D)
    neighbor_cell      (nfaces, ncells)            cell across each face, -1 on boundary
    neighbor_face      (nfaces, ncells)            local face of that cell, -1 on boundary
    boundary_labels    (nfaces, ncells)            int label on boundary faces, -1 inside
Cartesian meshes additionally have ``grid_coords`` (list of ``dim`` 1D node
arrays), ``grid_shape`` (cells per direction) and ``periodic``.
"""
import warnings
from math import factorial
from pathlib import Path
from typing import Callable

import numpy as np


# ====================================================================
# REFERENCE-ELEMENT TABLES
# ====================================================================
def local_face_nodes(element_type: str, dim: int) -> np.ndarray:
    """Local node numbers on each local face, shape (nodes_per_face, nfaces)."""
    if element_type == "hcube":
        local_nodes = np.arange(2 ** dim)
        columns = []
        for side in (0, 1):
            for axis in range(dim):
                columns.append(local_nodes[((local_nodes >> axis) & 1) == side])
        return np.array(columns).T
    if element_type == "simp":
        all_nodes = np.arange(dim + 1)
        return np.array([np.delete(all_nodes, face) for face in range(dim + 1)]).T
    raise ValueError(f"element_type '{element_type}' not supported; expected 'hcube' or 'simp'")


def nodes_per_cell(element_type: str, dim: int) -> int:
    return 2 ** dim if element_type == "hcube" else dim + 1


# ====================================================================
# MESH
# ====================================================================
class Mesh:
    """Cell-centered finite volume mesh (see module docstring for the layout).

    boundary_labels : None (all boundary faces labelled 1), an int array of shape
        (nfaces, ncells) (only entries on boundary faces are used), or a function
        of the node coordinates (dim, nodes_per_face) of a boundary face that
        returns its integer label.
    neighbors : optional precomputed (neighbor_cell, neighbor_face) pair; when
        omitted the neighbors are found by matching faces with identical nodes.
    """

    def __init__(self, element_type: str, node_coords: np.ndarray, cell_nodes: np.ndarray,
                 boundary_labels: Callable | np.ndarray | None = None,
                 neighbors: tuple[np.ndarray, np.ndarray] | None = None):
        node_coords = np.asarray(node_coords, dtype=float)
        cell_nodes = np.asarray(cell_nodes, dtype=int)

        self.element_type = element_type
        self.node_coords = node_coords
        self.cell_nodes = cell_nodes
        self.dim, self.nnodes = node_coords.shape
        self.ncells = cell_nodes.shape[1]

        if cell_nodes.shape[0] != nodes_per_cell(element_type, self.dim):
            raise ValueError(f"a {element_type} cell in {self.dim}D has "
                             f"{nodes_per_cell(element_type, self.dim)} nodes, "
                             f"got {cell_nodes.shape[0]}")

        self.face_nodes = local_face_nodes(element_type, self.dim)
        self.nfaces = self.face_nodes.shape[1]

        # Cartesian-only information, filled in by build_cartesian_mesh
        self.grid_coords = None
        self.grid_shape = None
        self.cartesian_axes = False  # Axis-aligned cells; permits Cartesian cutouts.
        self.periodic = False

        self._compute_geometry()
        if neighbors is None:
            neighbors = self._match_neighbors(cell_nodes)
        self.neighbor_cell, self.neighbor_face = neighbors
        self.boundary_labels = self._label_boundaries(boundary_labels)

    # ----------------------------------------------------------------
    # Geometry (affine cells: the Jacobian is constant inside each cell)
    # ----------------------------------------------------------------
    def _compute_geometry(self):
        dim, ncells, nfaces = self.dim, self.ncells, self.nfaces
        cell_node_coords = self.node_coords[:, self.cell_nodes]          # (dim, nodes_per_cell, ncells)

        self.cell_centers = cell_node_coords.mean(axis=1)

        # Columns of the Jacobian: edge vectors leaving local node 0
        if self.element_type == "hcube":
            edge_end_nodes = [1 << axis for axis in range(dim)]
        else:
            edge_end_nodes = list(range(1, dim + 1))
        edge_vectors = np.stack([cell_node_coords[:, node] - cell_node_coords[:, 0]
                                 for node in edge_end_nodes], axis=1)    # (dim, dim, ncells)
        jacobian = np.moveaxis(edge_vectors, 2, 0)                       # (ncells, dim, dim)
        jacobian_det = np.linalg.det(jacobian)
        if np.any(jacobian_det == 0.0):
            raise ValueError("mesh contains degenerate (zero volume) cells")
        jacobian_inverse = np.linalg.inv(jacobian)                       # row i = gradient of reference coord i

        # Outward normals and face areas
        if self.element_type == "hcube":
            self.cell_volumes = np.abs(jacobian_det)
            raw_normals = np.zeros((ncells, nfaces, dim))
            face_areas = np.ones((ncells, nfaces))
            for face in range(nfaces):
                axis, side = face % dim, face // dim
                raw_normals[:, face, :] = (1.0 if side else -1.0) * jacobian_inverse[:, axis, :]
                if dim > 1:
                    tangents = np.delete(jacobian, axis, axis=2)         # (ncells, dim, dim-1)
                    face_areas[:, face] = np.sqrt(np.linalg.det(np.swapaxes(tangents, 1, 2) @ tangents))
        else:
            self.cell_volumes = np.abs(jacobian_det) / factorial(dim)
            gradients = np.zeros((ncells, dim + 1, dim))                 # gradients of barycentric coordinates
            gradients[:, 1:, :] = jacobian_inverse
            gradients[:, 0, :] = -jacobian_inverse.sum(axis=1)
            raw_normals = -gradients                                     # face f faces away from node f
            face_areas = dim * self.cell_volumes[:, None] * np.linalg.norm(gradients, axis=2)

        normal_lengths = np.linalg.norm(raw_normals, axis=2, keepdims=True)
        self.face_normals = np.moveaxis(raw_normals / normal_lengths, (0, 1, 2), (2, 1, 0))  # (dim, nfaces, ncells)
        self.face_areas = face_areas.T                                   # (nfaces, ncells)

        face_node_coords = cell_node_coords[:, self.face_nodes, :]       # (dim, nodes_per_face, nfaces, ncells)
        self.face_centers = face_node_coords.mean(axis=1)                # (dim, nfaces, ncells)

        # Length scale per direction (cell width). For simplices the bounding box
        # overestimates the scale relevant for the CFL condition, so use 2|K|/|dK|.
        if self.element_type == "hcube":
            self.cell_widths = cell_node_coords.max(axis=1) - cell_node_coords.min(axis=1)
        else:
            self.cell_widths = np.tile(2.0 * self.cell_volumes / self.face_areas.sum(axis=0), (dim, 1))

    # ----------------------------------------------------------------
    # Connectivity
    # ----------------------------------------------------------------
    def _match_neighbors(self, cell_nodes):
        """Match every face with the face of the adjacent cell (same sorted node set)."""
        ncells, nfaces = self.ncells, self.nfaces
        nodes_on_faces = cell_nodes[self.face_nodes]                     # (nodes_per_face, nfaces, ncells)
        keys = np.sort(nodes_on_faces.reshape(self.face_nodes.shape[0], -1), axis=0)  # flat index = face*ncells + cell
        order = np.lexsort(keys[::-1])
        sorted_keys = keys[:, order]
        same_as_next = np.all(sorted_keys[:, 1:] == sorted_keys[:, :-1], axis=0)

        if np.any(same_as_next[1:] & same_as_next[:-1]):
            raise ValueError("a face is shared by more than two cells; mesh is not valid")

        neighbor_cell = -np.ones((nfaces, ncells), dtype=int)
        neighbor_face = -np.ones((nfaces, ncells), dtype=int)
        first = order[:-1][same_as_next]
        second = order[1:][same_as_next]
        for this, other in ((first, second), (second, first)):
            neighbor_cell[this // ncells, this % ncells] = other % ncells
            neighbor_face[this // ncells, this % ncells] = other // ncells
        return neighbor_cell, neighbor_face

    def _label_boundaries(self, boundary_labels):
        labels = -np.ones((self.nfaces, self.ncells), dtype=int)
        face_cells = np.argwhere(self.neighbor_cell < 0)                 # rows of (face, cell)
        if boundary_labels is None:
            labels[self.neighbor_cell < 0] = 1
        elif callable(boundary_labels):
            for face, cell in face_cells:
                face_node_ids = self.cell_nodes[self.face_nodes[:, face], cell]
                labels[face, cell] = int(boundary_labels(self.node_coords[:, face_node_ids]))
        else:
            boundary_labels = np.asarray(boundary_labels, dtype=int)
            if boundary_labels.shape != labels.shape:
                raise ValueError(f"expected boundary labels of shape {labels.shape}, got {boundary_labels.shape}")
            labels[self.neighbor_cell < 0] = boundary_labels[self.neighbor_cell < 0]
        return labels

    # ----------------------------------------------------------------
    # Convenience
    # ----------------------------------------------------------------
    @property
    def is_cartesian(self) -> bool:
        return self.grid_shape is not None

    @property
    def boundary_face_mask(self) -> np.ndarray:
        """(nfaces, ncells) True where a face lies on the domain boundary."""
        return self.neighbor_cell < 0

    def faces_with_label(self, label: int) -> np.ndarray:
        """(n, 2) array of (local face, cell) pairs on the boundary with the given label."""
        return np.argwhere(self.boundary_labels == label)

    def to_grid(self, values: np.ndarray) -> np.ndarray:
        """Reshape cell data (..., ncells) to (..., *grid_shape) for a Cartesian mesh."""
        if not self.is_cartesian:
            raise ValueError("to_grid is only available for Cartesian meshes")
        values = np.asarray(values)
        return values.reshape(values.shape[:-1] + tuple(self.grid_shape), order="F")

    def from_grid(self, values: np.ndarray) -> np.ndarray:
        """Inverse of ``to_grid``: (..., *grid_shape) -> (..., ncells)."""
        if not self.is_cartesian:
            raise ValueError("from_grid is only available for Cartesian meshes")
        values = np.asarray(values)
        return values.reshape(values.shape[:values.ndim - self.dim] + (self.ncells,), order="F")

    def __repr__(self):
        kind = "Cartesian " if self.is_cartesian else ""
        return f"<{kind}Mesh {self.dim}D '{self.element_type}': {self.ncells} cells, {self.nnodes} nodes>"

    # ----------------------------------------------------------------
    # Input / output
    # ----------------------------------------------------------------
    def save(self, file_name: str | Path):
        """Write the mesh to a .npz file (read back with ``load_mesh``)."""
        contents = dict(element_type=self.element_type, node_coords=self.node_coords,
                        cell_nodes=self.cell_nodes, boundary_labels=self.boundary_labels,
                        periodic=self.periodic, cartesian_axes=self.cartesian_axes)
        if self.is_cartesian:
            for axis, coords in enumerate(self.grid_coords):
                contents[f"grid_coords_{axis}"] = coords
        np.savez(file_name, **contents)


def load_mesh(file_name: str | Path) -> Mesh:
    """Read a mesh written by ``Mesh.save`` or by the drivers in base/mesh_generation."""
    data = np.load(file_name, allow_pickle=False)
    if "grid_coords_0" in data.files:
        grid_coords = [data[f"grid_coords_{axis}"] for axis in range(data["node_coords"].shape[0])]
        return build_cartesian_mesh(grid_coords, boundary_labels=data["boundary_labels"],
                                    periodic=bool(data["periodic"]))
    mesh = Mesh(str(data["element_type"]), data["node_coords"], data["cell_nodes"],
                boundary_labels=data["boundary_labels"])
    mesh.cartesian_axes = bool(data["cartesian_axes"]) if "cartesian_axes" in data.files else False
    return mesh


# ====================================================================
# BUILDERS
# ====================================================================
def build_cartesian_mesh(grid_coords: list[np.ndarray],
                         boundary_labels: Callable | np.ndarray | None = None,
                         periodic: bool | list[bool] = False) -> Mesh:
    """Tensor-product mesh from the node coordinates in each direction.

    grid_coords : list of ``dim`` strictly increasing 1D arrays; entry i holds the
        cell edges in direction i.
    boundary_labels : see ``Mesh``. Default: label ``face + 1`` where ``face`` is
        the local face number, i.e. 1..dim = lower sides (x_0 min, x_1 min, ...)
        and dim+1..2*dim = upper sides.
    periodic : one bool for all directions, or one per direction. Periodic
        faces are connected to the opposite side through the neighbor arrays
        (the nodes themselves are not merged).
    """
    grid_coords = [np.asarray(coords, dtype=float) for coords in grid_coords]
    dim = len(grid_coords)
    for axis, coords in enumerate(grid_coords):
        if coords.ndim != 1 or coords.size < 2 or np.any(np.diff(coords) <= 0):
            raise ValueError(f"grid_coords[{axis}] must be a strictly increasing 1D array with >= 2 entries")

    periodic_flags = np.broadcast_to(np.asarray(periodic, dtype=bool), (dim,))
    nodes_per_dim = np.array([coords.size for coords in grid_coords])
    cells_per_dim = nodes_per_dim - 1
    ncells = int(np.prod(cells_per_dim))

    # Nodes, first direction fastest
    node_grids = np.meshgrid(*grid_coords, indexing="ij")
    node_coords = np.array([grid.ravel(order="F") for grid in node_grids])
    node_strides = np.concatenate([[1], np.cumprod(nodes_per_dim)[:-1]])

    # Cell nodes from the multi-index of each cell and the corner bits of each local node
    cell_index = np.indices(tuple(cells_per_dim)).reshape(dim, -1, order="F")          # (dim, ncells)
    corner_bits = (np.arange(2 ** dim)[None, :] >> np.arange(dim)[:, None]) & 1         # (dim, 2**dim)
    node_index = cell_index[:, None, :] + corner_bits[:, :, None]                       # (dim, 2**dim, ncells)
    cell_nodes = np.einsum("d,dkc->kc", node_strides, node_index)

    # Neighbors straight from the cell indices (also valid for periodic directions
    # with only one or two cells, where matching faces by their nodes is ambiguous)
    neighbor_cell = -np.ones((2 * dim, ncells), dtype=int)
    neighbor_face = -np.ones((2 * dim, ncells), dtype=int)
    cell_strides = np.concatenate([[1], np.cumprod(cells_per_dim)[:-1]])
    for face in range(2 * dim):
        axis, step = face % dim, (1 if face >= dim else -1)
        shifted_index = cell_index.copy()
        shifted_index[axis] += step
        if periodic_flags[axis]:
            shifted_index[axis] %= cells_per_dim[axis]
        inside = (shifted_index[axis] >= 0) & (shifted_index[axis] < cells_per_dim[axis])
        neighbor_cell[face, inside] = cell_strides @ shifted_index[:, inside]
        neighbor_face[face, inside] = (face + dim) % (2 * dim)       # the opposite side

    if boundary_labels is None:
        boundary_labels = np.repeat(np.arange(1, 2 * dim + 1)[:, None], ncells, axis=1)

    mesh = Mesh("hcube", node_coords, cell_nodes, boundary_labels, (neighbor_cell, neighbor_face))
    mesh.cartesian_axes = True
    mesh.grid_coords = grid_coords
    mesh.grid_shape = tuple(int(n) for n in cells_per_dim)
    mesh.periodic = bool(periodic_flags.any())
    return mesh


def build_uniform_cartesian_mesh(lower: list[float], upper: list[float], cells_per_dim: list[int],
                                 boundary_labels: Callable | np.ndarray | None = None,
                                 periodic: bool | list[bool] = False) -> Mesh:
    """Uniform box [lower, upper] with ``cells_per_dim`` cells in each direction."""
    grid_coords = [np.linspace(lo, hi, n + 1) for lo, hi, n in zip(lower, upper, cells_per_dim)]
    return build_cartesian_mesh(grid_coords, boundary_labels, periodic)


def refine_edges(coarse_edges: np.ndarray, refinement_map: np.ndarray | None = None) -> np.ndarray:
    """Subdivide each coarse cell i of the 1D edge array into ``refinement_map[i]`` equal cells."""
    coarse_edges = np.asarray(coarse_edges, dtype=float)
    ncoarse_cells = coarse_edges.size - 1
    if ncoarse_cells < 1:
        raise ValueError("need at least two coarse edges")
    if refinement_map is None:
        return coarse_edges.copy()

    refinement_map = np.asarray(refinement_map)
    if refinement_map.size != ncoarse_cells:
        raise ValueError(f"refinement_map has {refinement_map.size} entries but there are "
                         f"{ncoarse_cells} coarse cells")
    if not np.issubdtype(refinement_map.dtype, np.integer):
        raise ValueError("all entries of refinement_map must be integers")
    if np.any(refinement_map < 1):
        raise ValueError("all entries of refinement_map must be positive")

    fine_edges = [coarse_edges[:1]]
    for left, right, nsub in zip(coarse_edges[:-1], coarse_edges[1:], refinement_map):
        fine_edges.append(np.linspace(left, right, nsub + 1)[1:])
    return np.concatenate(fine_edges)


def build_1d_cartesian_mesh(coarse_edges: np.ndarray, refinement_map: np.ndarray | None = None,
                            boundary_labels: Callable | np.ndarray | None = None,
                            periodic: bool = False) -> Mesh:
    """1D mesh from coarse cell edges, optionally subdividing coarse cell i into
    ``refinement_map[i]`` equal cells. Boundary labels: 1 = left, 2 = right."""
    return build_cartesian_mesh([refine_edges(coarse_edges, refinement_map)], boundary_labels, periodic)


def remove_unused_nodes(node_coords: np.ndarray, cell_nodes: np.ndarray):
    """Drop nodes not used by any cell and renumber the rest contiguously."""
    used_nodes, new_numbers = np.unique(cell_nodes.ravel(), return_inverse=True)
    return node_coords[:, used_nodes], new_numbers.reshape(cell_nodes.shape)


def build_unstructured_mesh(element_type: str, node_coords: np.ndarray, cell_nodes: np.ndarray,
                            boundary_labels: Callable | np.ndarray | None = None) -> Mesh:
    """Mesh from raw nodes and connectivity (e.g., a DistMesh triangulation).
    Unused nodes are removed."""
    node_coords, cell_nodes = remove_unused_nodes(np.asarray(node_coords, dtype=float), np.asarray(cell_nodes, dtype=int))
    mesh = Mesh(element_type, node_coords, cell_nodes, boundary_labels)
    if np.any(mesh.cell_volumes <= 0):
        warnings.warn("mesh has cells with non-positive volume")
    return mesh


def build_jittered_line_mesh(lower: float, upper: float, ncells: int, periodic: bool = False,
                             jitter: float = 0.0, seed: int = 0) -> Mesh:
    """1D mesh of [lower, upper] with ``ncells`` line "simp" cells of random size: the interior
    nodes of a uniform mesh are moved by up to jitter/2 of the cell size (0 = uniform; keep it
    < 1). The end nodes stay fixed. Being "simp" cells, it runs through the unstructured
    (simplex) code path rather than the Cartesian one.

    periodic : connect the two end faces through the neighbor arrays (needs >= 2 cells).
    Boundary labels when not periodic follow build_cartesian_mesh: 1 = left end, 2 = right end.
    """
    if periodic and ncells < 2:
        raise ValueError("a periodic line needs at least 2 cells")
    h = (upper - lower) / ncells
    x = lower + h * np.arange(ncells + 1, dtype=float)
    if jitter > 0.0:
        x[1:-1] += jitter * h * np.random.default_rng(seed).uniform(-0.5, 0.5, ncells - 1)
    x[-1] = upper
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("jitter too large: some cells have non-positive length")
    cell_nodes = np.vstack([np.arange(ncells), np.arange(1, ncells + 1)])
    mesh = Mesh("simp", x[None, :], cell_nodes)

    end_node = {}                                     # boundary (face, cell) at node 0 and node ncells
    for face, cell in np.argwhere(mesh.neighbor_cell < 0):
        end_node[int(cell_nodes[mesh.face_nodes[0, face], cell])] = (face, cell)
    (fl, cl), (fr, cr) = end_node[0], end_node[ncells]
    labels = -np.ones((mesh.nfaces, mesh.ncells), dtype=int)
    if periodic:
        mesh.neighbor_cell[fl, cl], mesh.neighbor_face[fl, cl] = cr, fr
        mesh.neighbor_cell[fr, cr], mesh.neighbor_face[fr, cr] = cl, fl
    else:
        labels[fl, cl], labels[fr, cr] = 1, 2
    mesh.boundary_labels = labels
    mesh.periodic = bool(periodic)
    return mesh


def build_triangulated_box_mesh(lower: list[float], upper: list[float], cells_per_dim: list[int],
                                periodic: bool | list[bool] = False, jitter: float = 0.0,
                                seed: int = 0) -> Mesh:
    """2D triangle ("simp") mesh of the box [lower, upper]: each of the n1 x n2 squares is split
    into two triangles, with the diagonal direction alternating like a checkerboard (no preferred
    direction).

    periodic : one bool, or one per direction. Faces on opposite sides are connected through the
        neighbor arrays (like build_cartesian_mesh); the nodes themselves are not merged, so every
        triangle keeps its true geometry. Needs at least 2 cells in each periodic direction.
    jitter : random node displacement as a fraction of the cell size in each direction (0 =
        regular split squares; keep it <= 0.3 so no triangle inverts). Periodic images of a node
        move together; nodes on non-periodic sides only slide along them.
    seed : random seed for the jitter (the same arguments always give the same mesh).

    Boundary labels on non-periodic sides follow build_cartesian_mesh: 1 = x_0 min,
    2 = x_1 min, 3 = x_0 max, 4 = x_1 max.
    """
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    n = np.asarray(cells_per_dim, dtype=int)
    if lower.shape != (2,) or upper.shape != (2,) or n.shape != (2,):
        raise ValueError("build_triangulated_box_mesh is 2D: give two bounds and two cell counts")
    per = np.broadcast_to(np.asarray(periodic, dtype=bool), (2,))
    if np.any(per & (n < 2)):
        raise ValueError("a periodic direction needs at least 2 cells")
    h = (upper - lower) / n

    # Lattice index (i, j) of every node; node number = i + (n1 + 1) j
    lattice = np.indices(tuple(n + 1)).reshape(2, -1, order="F")                   # (2, nnodes)
    wrapped = lattice.copy()                                                        # periodic images share an index
    for k in range(2):
        if per[k]:
            wrapped[k] %= n[k]
    image = wrapped[0] + (n[0] + 1) * wrapped[1]                                    # one id per periodic class

    node_coords = lower[:, None] + lattice * h[:, None]
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        shift = rng.uniform(-0.5, 0.5, (2, node_coords.shape[1]))[:, image] * jitter * h[:, None]
        for k in range(2):
            if not per[k]:                                                          # stay on the side
                shift[k, (lattice[k] == 0) | (lattice[k] == n[k])] = 0.0
        node_coords = node_coords + shift

    # Two counter-clockwise triangles per square, diagonal alternating with (i + j) % 2
    i, j = np.indices(tuple(n)).reshape(2, -1, order="F")
    a = i + (n[0] + 1) * j
    b, c = a + 1, a + n[0] + 1
    d = c + 1
    even = (i + j) % 2 == 0
    first = np.where(even, [a, b, d], [a, b, c])
    second = np.where(even, [a, d, c], [b, d, c])
    cell_nodes = np.concatenate([first, second], axis=1)                            # (3, 2 n1 n2)

    xy = node_coords[:, cell_nodes]                                                 # (2, 3, ncells)
    signed_area = 0.5 * ((xy[0, 1] - xy[0, 0]) * (xy[1, 2] - xy[1, 0])
                         - (xy[0, 2] - xy[0, 0]) * (xy[1, 1] - xy[1, 0]))
    if np.any(signed_area <= 0.0):
        raise ValueError("jitter too large: some triangles are inverted or degenerate")

    mesh = Mesh("simp", node_coords, cell_nodes)          # interior faces matched by node numbers

    # Connect the faces on opposite periodic sides (same nodes up to periodic images)
    neighbor_cell, neighbor_face = mesh.neighbor_cell.copy(), mesh.neighbor_face.copy()
    if per.any():
        partner = {}
        for face, cell in np.argwhere(neighbor_cell < 0):
            key = tuple(sorted(image[cell_nodes[mesh.face_nodes[:, face], cell]]))
            partner.setdefault(key, []).append((face, cell))
        for pair in partner.values():
            if len(pair) == 2:
                (f1, c1), (f2, c2) = pair
                neighbor_cell[f1, c1], neighbor_face[f1, c1] = c2, f2
                neighbor_cell[f2, c2], neighbor_face[f2, c2] = c1, f1
    mesh.neighbor_cell, mesh.neighbor_face = neighbor_cell, neighbor_face

    # Labels on the remaining (non-periodic) boundary faces
    labels = -np.ones((mesh.nfaces, mesh.ncells), dtype=int)
    for face, cell in np.argwhere(neighbor_cell < 0):
        ij = lattice[:, cell_nodes[mesh.face_nodes[:, face], cell]]                 # (2, 2) lattice of its nodes
        for label, (k, side) in enumerate(((0, 0), (1, 0), (0, n[0]), (1, n[1])), start=1):
            if np.all(ij[k] == side):
                labels[face, cell] = label
    mesh.boundary_labels = labels
    mesh.periodic = bool(per.any())
    return mesh
