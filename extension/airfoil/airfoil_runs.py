"""Run the airfoil model at many input points (in parallel) and store the results.

Shared by airfoil_mc.py and airfoil_pce.py. A results file (npz) holds, per run:
    X (n, d)          physical inputs (columns: airfoil_inputs.NAMES)
    <qoi> (n,)        scalar QoIs (airfoil_model.SCALAR_QOIS), NaN for a failed run
    cp_surf (n, ns)   surface Cp at the airfoil cells (x_surf (ns,), the same for every run)
    ok, converged, iterations, residual, seconds (n,)
    meta              settings (nref, tol, max_iter, cfl), as a JSON string
New runs are appended; a file written with other settings is refused.
"""
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import airfoil_inputs as inp
import airfoil_model as model

HERE = Path(__file__).resolve().parent


def results_dir(kind, nref):
    """Output folder of a study: MC-RESULTS.NREF.<n> or PCE-RESULTS.NREF.<n> (next to this file)."""
    return HERE / f"{kind}-RESULTS.NREF.{nref}"


def evaluate_one(x, settings):
    """One model run at physical inputs x (d,). Never raises: failures give ok = False."""
    params = dict(zip(inp.NAMES, x))
    try:
        out, _ = model.run_case(params["mach"], params["gamma"], params["thickness"],
                                nref=settings["nref"], tol=settings["tol"],
                                max_iter=settings["max_iter"], cfl=settings["cfl"])
        out["ok"] = True
        return out
    except Exception as exc:                        # diverged run, folded mesh, ...
        return dict(ok=False, error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc())


def evaluate(X, settings, workers=1, label=""):
    """Run every row of X; returns a list of result dicts in the order of X."""
    X = np.atleast_2d(X)
    results = [None] * len(X)
    t0 = time.perf_counter()
    if workers <= 1:
        for i, x in enumerate(X):
            results[i] = evaluate_one(x, settings)
            _progress(label, i + 1, len(X), results[i], t0)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(evaluate_one, x, settings): i for i, x in enumerate(X)}
            for done, fut in enumerate(as_completed(futures), start=1):
                results[futures[fut]] = fut.result()
                _progress(label, done, len(X), results[futures[fut]], t0)
    return results


def _progress(label, done, total, r, t0):
    status = (f"cd = {r['cd']:.4f}, x_shock = {r['x_shock']:.3f}, {r['iterations']} it"
              + ("" if r["converged"] else " (NOT converged)")) if r["ok"] else f"FAILED: {r['error']}"
    print(f"[{label}] {done}/{total}  {time.perf_counter() - t0:7.0f} s  {status}", flush=True)


def default_workers():
    return max(1, (os.cpu_count() or 2) - 1)


# ------------------------------------------------------------------ storage
def to_arrays(X, results, ns):
    n = len(X)
    data = {"X": np.atleast_2d(X).astype(float), "cp_surf": np.full((n, ns), np.nan)}
    for q in model.SCALAR_QOIS:
        data[q] = np.array([r[q] if r["ok"] else np.nan for r in results])
    for key, fill in (("converged", False), ("iterations", 0), ("residual", np.nan), ("seconds", np.nan)):
        data[key] = np.array([r[key] if r["ok"] else fill for r in results])
    data["ok"] = np.array([r["ok"] for r in results])
    for i, r in enumerate(results):
        if r["ok"]:
            data["cp_surf"][i] = r["cp_surf"]
    return data


def x_surface(nref):
    """x of the airfoil cells (sorted), the abscissa of cp_surf (unchanged by the thickness morph)."""
    mesh = model.base_mesh(nref)
    faces, cells = np.nonzero(mesh.boundary_labels == model.LABEL_AIRFOIL)
    return np.sort(mesh.face_centers[0, faces, cells])


def save(path, data, settings):
    """Append data (dict of arrays) to the results file at path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps(settings, sort_keys=True)
    if path.exists():
        old = load(path)
        if old["meta"] != meta:
            raise ValueError(f"{path} was written with other settings:\n  {old['meta']}\nvs\n  {meta}")
        data = {k: np.concatenate([old[k], data[k]]) for k in data}
    np.savez(path, meta=meta, x_surf=x_surface(settings["nref"]), names=np.array(inp.NAMES), **data)
    return data


def load(path):
    with np.load(path, allow_pickle=False) as f:
        out = {k: f[k] for k in f.files}
    out["meta"] = str(out["meta"])
    return out


def settings_from_args(args):
    return dict(nref=args.nref, tol=args.tol, max_iter=args.max_iter, cfl=args.cfl,
                inputs=[[n, k, list(ab)] for n, k, ab in inp.INPUTS])


def add_model_args(ap):
    ap.add_argument("--nref", type=int, default=0, help="mesh refinement 0..5 (0: 647 cells, ~30-40 s a run)")
    ap.add_argument("--tol", type=float, default=1e-6, help="relative density residual to stop at")
    ap.add_argument("--max-iter", type=int, default=20000)
    ap.add_argument("--cfl", type=float, default=0.8)
    ap.add_argument("--workers", type=int, default=default_workers())
