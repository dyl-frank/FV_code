import warnings
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import cfdedu_py.mesh.sgndist as _sgndist
from cfdedu_py.mesh.create_mesh import create_mesh

_MESH_DIR = Path(__file__).resolve().parent / "meshes"


def _make_sgndist(info):
    """Rebuild the signed distance function from the (name, args...) record
    stored in the mesh file; None if the generator is not available."""
    info = np.atleast_1d(info)
    name = str(info[0])
    args = [a for a in info[1:]]
    args = [a.item() if isinstance(a, np.ndarray) and a.ndim == 0 else a for a in args]
    args = [int(a) if isinstance(a, (float, np.floating)) and float(a).is_integer() else a for a in args]
    fcn = getattr(_sgndist, name, None)
    if fcn is None:
        warnings.warn(f"Signed distance function generator '{name}' not available")
        return None
    return fcn(*args)


def load_mesh_data(mshnm, etype, nref, porder, map=None, dire=None):
    """Load mesh data from the database.

    Returns (xcg, e2vcg, e2bnd, sgndist); e2vcg is 0-based (the files store
    1-based MATLAB indices). MAP is an optional function applied to xcg."""
    dire = _MESH_DIR if dire is None else Path(dire)
    fname = dire / f"{mshnm}-{etype}-nref{nref}p{porder}.mat"
    dat = loadmat(fname, squeeze_me=True)

    sgndist = None
    if "sgndist_info" in dat:
        sgndist = _make_sgndist(dat["sgndist_info"])

    xcg = np.asarray(dat["xcg"], dtype=float)
    if map is not None:
        xcg = map(xcg)
    e2vcg = np.asarray(dat["e2vcg"]).astype(int) - 1
    e2bnd = np.asarray(dat["e2bnd"], dtype=float)
    return xcg, e2vcg, e2bnd, sgndist


def load_mesh(mshnm, etype, nref, porder, map=None, dire=None):
    """Load mesh from the database and return the mesh structure (see notation.md).

    MSHNM : Prefix of mesh file; ETYPE, NREF, PORDER : see notation.md;
    DIRE : path to the directory of mesh files (default: ``mesh/meshes``)."""
    xcg, e2vcg, e2bnd, sgndist = load_mesh_data(mshnm, etype, nref, porder, map, dire)
    return create_mesh(etype, xcg, e2vcg, e2bnd, sgndist)
