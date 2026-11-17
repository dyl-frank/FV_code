"""Driver: N-dimensional Cartesian mesh (uniform box or 1D mesh with coarse-cell refinement).

Examples
--------
    python generate_cartesian.py --cells 64                       # 1D, [0, 1]
    python generate_cartesian.py --cells 32 32 --upper 2 1        # 2D, [0, 2] x [0, 1]
    python generate_cartesian.py --cells 16 16 16 --periodic      # 3D, fully periodic
    python generate_cartesian.py --coarse-edges 0 0.4 0.6 1 --refinement 4 16 4   # graded 1D

Boundary labels are 1..dim (lower sides of x_0, x_1, ...) and dim+1..2*dim (upper sides).
"""
import argparse

import numpy as np

import common
from mesh import build_1d_cartesian_mesh, build_uniform_cartesian_mesh


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", type=int, nargs="+", help="number of cells in each direction (uniform box)")
    parser.add_argument("--lower", type=float, nargs="+", help="lower corner (default: zeros)")
    parser.add_argument("--upper", type=float, nargs="+", help="upper corner (default: ones)")
    parser.add_argument("--coarse-edges", type=float, nargs="+", help="1D only: coarse cell edges")
    parser.add_argument("--refinement", type=int, nargs="+", help="1D only: subcells per coarse cell")
    parser.add_argument("--periodic", action="store_true", help="make all directions periodic")
    parser.add_argument("--name", default=None, help="output file name (without extension)")
    parser.add_argument("--output-directory", default=None)
    return parser.parse_args()


def main():
    arguments = parse_arguments()

    if arguments.coarse_edges is not None:
        refinement_map = None if arguments.refinement is None else np.array(arguments.refinement, dtype=int)
        mesh = build_1d_cartesian_mesh(np.array(arguments.coarse_edges), refinement_map,
                                       periodic=arguments.periodic)
        default_name = f"cartesian1d_{mesh.ncells}cells"
    elif arguments.cells is not None:
        dim = len(arguments.cells)
        lower = arguments.lower or [0.0] * dim
        upper = arguments.upper or [1.0] * dim
        mesh = build_uniform_cartesian_mesh(lower, upper, arguments.cells, periodic=arguments.periodic)
        default_name = f"cartesian{dim}d_" + "x".join(str(n) for n in arguments.cells)
    else:
        raise SystemExit("give either --cells or --coarse-edges")

    file_path = common.output_path((arguments.name or default_name) + ".npz", arguments.output_directory)
    mesh.save(file_path)
    print(f"{mesh} -> {file_path}")


if __name__ == "__main__":
    main()
