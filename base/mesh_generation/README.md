# Mesh generation drivers

Scripts that build a mesh with `src/mesh.py` / `src/distmesh.py` and save it as `.npz`
(default folder: `base/mesh_generation/meshes/`). Load one in the solver with
`mesh.load_mesh(path)`.

| Driver | Mesh |
|---|---|
| `generate_cartesian.py` | N-d uniform box, or 1D with per-coarse-cell refinement; optional periodicity |
| `generate_regular_polygon.py` | triangles in a regular polygon (DistMesh) |
| `convert_cfdedu_mesh.py` | converts pre-generated cfdedu `.mat` triangle meshes to `.npz` (incl. the Notre Dame logo, `nd0-simp-nref{0,1,2}p1`) |
| `generate_naca0012.py` | triangles around a NACA 0012 half-airfoil (DistMesh) |

Run any with `--help`. To add a driver: `import common` (puts `src/` on the path), build a
`Mesh`, call `mesh.save(common.output_path("name.npz"))`.
