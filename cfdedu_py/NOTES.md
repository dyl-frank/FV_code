# cfdedu_py

Pure-Python port of the MATLAB `cfdedu` package converted using Claude Sonnet 5.5-medium (same directory layout, same function
names, one module per MATLAB file). Requires `numpy`, `scipy`, `matplotlib`.
`distmeshsurface` additionally needs `scikit-image`, `dexpr` needs `sympy`.

## Layout

| MATLAB (`cfdedu/`)            | Python (`cfdedu_py/`)                         |
|-------------------------------|-----------------------------------------------|
| `_basis/*.m`                  | `basis/*.py`                                  |
| `_geom/*.m`                   | `geom/*.py`                                   |
| `_util/*.m`                   | `util/*.py` (`tensprod.py` holds the 4 `tensprod_*` functions) |
| `_claw/Advection.m`           | `claw/Advection.py`                           |
| `_mesh/*.m`                   | `mesh/*.py`                                   |
| `_mesh/_sgndist/*.m`          | `mesh/sgndist/` (all in `sgndist.py`, re-exported per name) |
| `_mesh/_meshgen/*.m`          | `mesh/meshgen/*.py`                           |
| `_mesh/_distmesh/*.m,*.cpp`   | `mesh/distmesh/` (see below)                  |
| `_mesh/_meshes/*.mat`         | `mesh/meshes/*.mat` (copied unchanged, read with `scipy.io.loadmat`) |
| `mesh_demos.m`                | `mesh_demos.py`                               |
| `notation.m`                  | `notation.md`                                 |
| `init.m`, `add_subdirs_to_path.m` | not needed (Python packages)              |

DistMesh: `distance_functions.py` (all `d*`, `h*`, `p*` functions, plus ports of the
`dsegment`/`dellipse`/`dellipsoid` MEX files), `mesh_utils.py` (`simpvol`, `simpqual`,
`circumcenter`, `uniformity`, `fixmesh`, `boundedges`, `surftri`, `bndproj`, `mkt2t`,
`uniref`), `distmesh2d.py`, `distmesh2doriginal.py`, `distmeshnd.py`,
`distmeshsurface.py` (includes `trisurfupd`), `simpplot.py`, `meshdemo2d.py`,
`meshdemond.py`, `dexpr.py`.

## Conventions that differ from MATLAB

* **0-based indices.** `e2vcg`, `f2n`, `d2n`, `v2n`, `e2e`, `n2e`, mesh element and
  face numbers are all 0-based. The `.mat` mesh files keep the MATLAB 1-based
  `e2vcg`; `load_mesh` converts, and the mesh generators write 1-based files.
* **No NaN in integer arrays.** `e2e` (`[element, face]` of the neighbour) and
  `n2e` use `-1` where MATLAB used `NaN`. `e2bnd` is still a float array with `NaN`
  for interior faces.
* **Array shapes and memory order are as in MATLAB** (e.g. `Qv` is
  `(nnpe, ndim+1, nx)`, `r2z` is `(ndim, ndim, nr, nf)`, `xcf` is `(ndim, nf, nelem)`).
  Wherever MATLAB's column-major `reshape`/`(:)` mattered, `order="F"` is used.
* **Structs** are `types.SimpleNamespace` (`from cfdedu_py.util.struct import struct`).
  Function handles are plain callables.
* **Distance/size functions** take points as rows `(N, NDIM)` and return `(N,)`.
* **Multiple return values** are tuples; `load_mesh` returns the mesh structure,
  `load_mesh_data` returns `(xcg, e2vcg, e2bnd, sgndist)` (MATLAB's 3/4-output forms).
* **Randomness**: `distmesh2d`/`distmeshnd` take `rng=` (seed or `numpy.random.Generator`)
  for the rejection method, so regenerated meshes are not identical to the stored ones.
* **Plotting** in `distmesh2d` is off by default (`plot=True` to enable); the mesh
  generators take `plot=`, `save=`, `dire=`.
* `create_polysp_nodal_*` evaluate the face basis with `r2z[:, 0, :, f]`
  (MATLAB: `squeeze(r2z(:,1,:,f))`, which mis-shapes the 1D case).
* `uniquetol` in `construct_conn_from_xdg` is replaced by a KD-tree based merge of
  nodes within `tol*max(abs(x))`, numbering unique nodes in lexicographic order.

## Known gaps inherited from the MATLAB code

* `Advection`: `inumflux`, `bndstvc`, `bndflux` are still `TODO` stubs.
* The `rectangle0*` mesh files reference `create_sgndist_rectangle0`, which does not
  exist in the MATLAB sources either; `load_mesh` warns and returns `sgndist=None`.
* `create_mesh_cart_with_ghost_cells` on a domain with a re-entrant corner (the
  forward-step demo) creates two coincident ghost cells at the corner, so the
  "mesh is not conforming" warning is expected there.
