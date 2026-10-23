"""Python port of the MATLAB ``cfdedu`` package (meshes, local function spaces,
element geometry, and conservation-law helpers).

Import functions from their modules, e.g.::

    from cfdedu_py.mesh.load_mesh import load_mesh
    msh = load_mesh("regpoly0cfg2", "simp", 0, 1)

See NOTES.md for the conventions that differ from the MATLAB version
(0-based indices, -1 instead of NaN in integer connectivity arrays, ...).
"""
