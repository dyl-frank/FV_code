"""Monte Carlo uncertainty quantification of tsunami wave height at gauge locations.

Source uncertainty: the single-patch Okada fault parameters are drawn from the priors in
tohoku/priors.py (potency, length, width, strike, dip, rake, edge depth and
position). Each sample gives an initial sea-surface displacement (Okada 1985), which is
propagated with the shallow-water model of tohoku/model.py (same setup as
../tsunami/tsunami.py). Gauge time series are recorded every time step and reduced to
quantities of interest (QoI).

Per sample, per gauge, stored in results/sample_XXXXX.npz:
    eta_max, eta_min   max / min surface elevation [m]
    amp                eta_max - eta_min (peak-to-trough wave height) [m]
    t_arrival          first time |eta| > --arrival-thresh [s] (NaN if never)
    eta_ts             eta resampled on a regular time grid (--ts-dt)
Samples are written one file at a time, so an interrupted run resumes where it stopped.

Usage (from this folder):
    python mc_tsunami.py -n 200 --hours 3 --res 3 --workers 8
Several jobs can share one results folder: give all the same settings (including -n) and
different --task numbers (see ../../run_mc.uge, an array job).

    python mc_analyze.py            # statistics, convergence, sensitivities, figures
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tohoku import paths, priors                                     # noqa: E402
from tohoku.constants import DOMAIN, LEGACY_DOMAIN                   # noqa: E402
from tohoku.gauges import all_gauges                                 # noqa: E402
from tohoku.sources import sample_displacement                       # noqa: E402


class Model:
    """Domain and solver built once per process; `run(s, i)` simulates prior sample i."""

    def __init__(self, res=3, hours=3.0, cfl=0.4, ts_dt=60.0, bc="flather", gauges=None):
        from tohoku.model import Domain, TsunamiModel
        self.hours = hours
        self.dom = Domain(res)
        self.model = TsunamiModel(self.dom, gauges or all_gauges(), cfl=cfl, bc=bc, snapshots=False)
        self.names = self.model.names
        self.t_grid = np.arange(0.0, hours * 3600.0 + 1e-9, ts_dt)

    def displacement(self, s, i):
        return np.where(self.dom.ocean, sample_displacement(self.dom.LON, self.dom.LAT, s, i), 0.0)

    def run(self, eta0, thresh=0.1):
        t, eta = self.model.run(eta0, self.hours)                    # eta: (ngauge, nt)
        if not np.isfinite(eta).all():
            raise FloatingPointError("non-finite gauge values")
        hit = np.abs(eta) > thresh
        t_arr = np.where(hit.any(1), t[hit.argmax(1)], np.nan)
        return dict(eta_max=eta.max(1), eta_min=eta.min(1), amp=eta.max(1) - eta.min(1), t_arrival=t_arr,
                    eta_ts=np.array([np.interp(self.t_grid, t, e) for e in eta]).astype(np.float32),
                    uplift_max=float(eta0.max()), subsidence_min=float(eta0.min()))


_M = None


def save_atomic(path, **arrays):
    """Write an npz so that readers and resumed runs never see a partial file."""
    tmp = path.with_name(f"tmp_{os.uname().nodename}_{os.getpid()}_{path.name}")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def check_config(out, cfg):
    """Record the settings of a results folder, or stop if they differ. Safe when array tasks start together."""
    f = out / "config.json"
    try:
        with open(f, "x") as fh:
            fh.write(json.dumps(cfg))
        return
    except FileExistsError:
        pass
    for _ in range(50):                                   # another task may still be writing it
        try:
            old = json.loads(f.read_text())
            break
        except json.JSONDecodeError:
            time.sleep(0.2)
    else:
        sys.exit(f"unreadable {f}")
    if "n" not in old:                                    # folders written before n was recorded
        old["n"] = len(np.load(out / "samples.npz")["lon"])
    old.setdefault("bc", "out")                           # folders written before these were recorded
    old.setdefault("domain", list(LEGACY_DOMAIN))
    if old != cfg:
        diff = {k: (old.get(k), v) for k, v in cfg.items() if old.get(k) != v}
        sys.exit(f"{f} differs from the current settings (stored, requested): {diff}\n"
                 f"use another --out or delete {out}")


def _init_worker(kw, nthreads):
    global _M
    import numba
    numba.set_num_threads(nthreads)
    _M = Model(**kw)


def _work(job):
    i, s_i, out, thresh = job
    s = {k: np.array([v]) for k, v in s_i.items()}
    t0 = time.time()
    try:
        r = _M.run(_M.displacement(s, 0), thresh)
    except Exception as e:                                     # a failed sample must not kill the run
        return i, f"FAILED: {e}", 0.0
    save_atomic(out / f"sample_{i:05d}.npz", **r)
    return i, "ok", time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=100, help="number of samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["tohoku", "future"], default="tohoku")
    ap.add_argument("--mw", type=float, default=None, help="'future' mode only")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--res", type=int, default=3, help="grid spacing in arc-minutes")
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--ts-dt", type=float, default=60.0, help="time spacing of stored gauge series [s]")
    ap.add_argument("--bc", choices=["flather", "out"], default="flather", help="open boundary condition")
    ap.add_argument("--arrival-thresh", type=float, default=0.1, help="|eta| defining arrival [m]")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (numba threads split between them)")
    ap.add_argument("--task", type=int, default=0, help="this task's number, 0 .. ntasks-1 (array jobs)")
    ap.add_argument("--ntasks", type=int, default=1, help="split the n samples between this many tasks")
    ap.add_argument("--out", default=str(paths.MC_RESULTS))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    if not 0 <= args.task < args.ntasks:
        ap.error("--task must be in 0 .. ntasks-1")
    cfg = {k: getattr(args, k) for k in ("n", "seed", "mode", "mw", "hours", "res", "cfl", "ts_dt", "arrival_thresh", "bc")}
    cfg["domain"] = list(DOMAIN)
    check_config(out, cfg)          # n is part of the settings: the draws for one n are NOT a prefix of another
    s = priors.sample(args.n, mode=args.mode, mw=args.mw, seed=args.seed)
    save_atomic(out / "samples.npz", **s)                       # prior draws (same in every task)
    todo = [i for i in range(args.task, args.n, args.ntasks) if not (out / f"sample_{i:05d}.npz").exists()]
    print(f"{args.n} samples, task {args.task + 1}/{args.ntasks}: {len(todo)} to run, {args.workers} worker(s)")
    kw = dict(res=args.res, hours=args.hours, cfl=args.cfl, ts_dt=args.ts_dt, bc=args.bc)
    jobs = [(i, {k: v[i] for k, v in s.items()}, out, args.arrival_thresh) for i in todo]
    cores = int(os.environ.get("NSLOTS", os.cpu_count() or 1))      # NSLOTS: slots granted by the batch system
    nth = max(1, cores // args.workers)
    t0, done = time.time(), 0

    def report(i, status, dt):
        nonlocal done
        done += 1
        eta = (time.time() - t0) / done * (len(jobs) - done)
        print(f"[{done}/{len(jobs)}] sample {i}: {status}  ({dt:.0f} s, ETA {eta/60:.1f} min)", flush=True)

    if args.workers <= 1:
        _init_worker(kw, nth)
        for j in jobs:
            report(*_work(j))
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.workers, _init_worker, (kw, nth)) as pool:
            for r in pool.imap_unordered(_work, jobs):
                report(*r)
    meta = dict(names=np.array(_names(kw)), t_grid=np.arange(0.0, args.hours * 3600 + 1e-9, args.ts_dt))
    save_atomic(out / "meta.npz", **meta)
    print("done ->", out)


def _names(kw):
    if _M is not None:                       # single-process run: the model already exists
        return _M.names
    return Model(**kw).names


if __name__ == "__main__":
    main()
