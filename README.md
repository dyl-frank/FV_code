# FV_code
Finite volume code for CFD class final project

# Conventions
- Indexing first in component, then space index.

# Tests
One command, run from the repository root, runs every unit and regression test (Parts 2-5) and
then the bug-injection check. It is deterministic. It takes about 15 s once numba's kernel cache is
warm; the very first run on a fresh checkout (or after editing `src/fast_solver.py`) also compiles the
kernels, which takes about 2 minutes.

```
python run_tests.py              # unit + regression tests, then bug injection; exit code 0 = all pass
python run_tests.py --fast       # same without the bug-injection check
python run_tests.py -v           # full output of every step instead of one line each
python run_tests.py --drivers    # additionally run the tests/*/p3.x.py problem drivers (slow)
```

It runs, in order: `src/run_tests.py` (unit tests, regression tests T1, T4, T6, T8, T14, fast-solver
vs NumPy, and `src/mutation_tests.py`, which injects 61 plausible bugs one at a time and requires each
to be caught), `tests/Part2_tests/test_part2.py`, `tests/Part3_tests/test_part3.py`,
`tests/Part4_tests/test_part4.py`, `tests/unit/run_tests.py` (Part 3 and 5 unit tests) and the
regressions in `tests/regressions/` (Part 3 T1, Part 5 T6). A summary at the end lists each step.
Options for single groups or tests: `python src/run_tests.py -k <text> -v`. Convergence studies are
not part of this command; run them with `python tests/run_all.py --kind converg`.

# Meshes
Meshes are N-dimensional, cell-centered finite volume meshes (`src/mesh.py`).

- **Cell data layout:** `Q[ncomp, cell]`, with cells numbered by a single flat index
  (first coordinate fastest). On Cartesian meshes, `mesh.to_grid(Q)` gives the
  `Q[ncomp, i, j, k]` layout above and `mesh.from_grid` converts back.
- **Cell types:** `"hcube"` (line / quad / hex) and `"simp"` (line / triangle / tet).
- **Geometry:** `cell_centers (dim, ncells)`, `cell_volumes (ncells)`,
  `face_centers / face_normals (dim, nfaces, ncells)` (unit outward normals),
  `face_areas (nfaces, ncells)`.
- **Connectivity:** `neighbor_cell` / `neighbor_face (nfaces, ncells)`, `-1` on the boundary.
- **Boundaries:** `boundary_labels (nfaces, ncells)`, `-1` for interior faces. Cartesian
  meshes label faces `1..dim` (lower sides of x0, x1, ...) and `dim+1..2*dim` (upper sides);
  in 1D, 1 = left and 2 = right.

Building meshes in code:
```python
from mesh import (build_1d_cartesian_mesh, build_uniform_cartesian_mesh,
                  build_cartesian_mesh, build_unstructured_mesh, load_mesh)

mesh = build_1d_cartesian_mesh(coarse_edges, refinement_map)           # refinement_map[i] = subcells in coarse cell i
mesh = build_uniform_cartesian_mesh([0, 0], [2, 1], [64, 32], periodic=[True, False])
mesh = build_cartesian_mesh([x_edges, y_edges, z_edges])              # arbitrary tensor-product grid
mesh = load_mesh("base/mesh_generation/meshes/naca0012_farfield0_ref1.npz")
```

## Mesh generation drivers
Scripts in `base/mesh_generation/` generate meshes and save them as `.npz`
(into `base/mesh_generation/meshes/`); run any of them with `--help`.

| Driver | Mesh |
|---|---|
| `generate_cartesian.py` | N-d uniform box, or 1D with per-coarse-cell refinement; optional periodicity |
| `generate_regular_polygon.py` | triangles in a regular polygon (DistMesh) |
| `convert_cfdedu_mesh.py` | converts pre-generated cfdedu `.mat` triangle meshes to `.npz` (incl. the Notre Dame logo, `nd0-simp-nref{0,1,2}p1`) |
| `generate_naca0012.py` | triangles around a NACA 0012 half-airfoil (DistMesh) |

```
python base/mesh_generation/generate_cartesian.py --cells 64 64 --upper 2 1
python base/mesh_generation/generate_cartesian.py --coarse-edges 0 0.4 0.6 1 --refinement 4 16 4
python base/mesh_generation/generate_naca0012.py --far-field 0 --refinement 1
python base/mesh_generation/convert_cfdedu_mesh.py cfdedu_py/mesh/meshes/nd0-simp-nref*p1.mat
```

The Notre Dame logo meshes (`meshes/nd0-simp-nref{0,1,2}p1.npz`, 4379 / 17516 / 70064 triangles)
are converted from cfdedu's stored files; the original generator is not in the repo, so they
cannot be regenerated at other refinements. Boundary labels: 1 = short segment on the bottom
edge, 2 = short segment on the top edge, 3 = the rest of the logo outline.
To add a driver, `import common` (puts `src/` on the path), build a `Mesh`, and call
`mesh.save(common.output_path("name.npz"))`. Unstructured generation uses
`src/distmesh.py`.
