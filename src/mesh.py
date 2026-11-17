import numpy as np
class Mesh:
    def __init__(self, dim : int, xc : np.ndarray, edges : np.ndarray, dV : np.ndarray):
        self.dim = dim
        self.xc = [xc]
        self.edges = edges
        self.dV = dV
        self.ncells = (xc.size,)
        self.nEdges = (edges.size,)

        # Error checking
        if len(xc.shape) != dim:
            raise ValueError(f"Array of cell centers must be dimension {dim}")


# TODO: Inherit / read from Zahrs code.

# def load_mesh_from_npz(fname):
#     msh = np.load(fname)
#     return Mesh(msh.dim, msh.xc, msh.dV)

def build_1d_cartesian_mesh(coarse_edges : np.ndarray, refinement_map : np.ndarray = None):
    if refinement_map is not None:
        if refinement_map.size != coarse_edges.size - 1:
            raise ValueError(f"If using a refinement map, array of refinement levels ({refinement_map.size}) must be equal length to the number of cells ({coarse_edges.size - 1}) ")
        if 0 in refinement_map:
            raise ValueError("If using a refinment map, all levels of refinement must be positive integers")
        if refinement_map.dtype != int:
            raise ValueError("If using a refinement map, all entries must be integers")
    else:
        refinement_map = np.array( [ 1 for _ in range( coarse_edges.size - 1) ], dtype=int )

    # Build the mesh
    edges = np.array( [ coarse_edges[0] ])
    if refinement_map.size >= 1:
        for i, r in enumerate(refinement_map):
            xL, xR = coarse_edges[i], coarse_edges[i+1]
            edges = np.append( edges, np.linspace(xL, xR, r + 1)[1:] )

    xc = 0.5 * ( edges[:-1] + edges[1:] )
    dV = edges[1:] - edges[:-1]

    return Mesh( 1, xc, edges, dV )

            
