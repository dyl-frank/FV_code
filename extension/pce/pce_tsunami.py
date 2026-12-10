"""Training runs for the polynomial chaos expansion (PCE): the PCE counterpart of mc_tsunami.py.

Instead of random draws, the model is run at the n points of a fixed experimental design over the
nine independent inputs of the 'tohoku' prior (pce_inputs.py): a Latin hypercube by default, as in
PCE_Sensitivity_Analy, or a scrambled Sobol sequence. The design is defined by (n, rule, seed), so
every job regenerates the same points.

All runs go into ONE file, PCE-RESULTS.ORDER.<order>.RES.<res>/pce_samples.bin (same format as the Monte Carlo file,
../monte_carlo/mc_store.py), one record per design point, with the design index in `design_idx`.
Any number of jobs can work on one design at the same time: a worker claims the next free point by
creating claims/NNNNN (atomic), so each point is run once. Failed runs are kept (ok = 0) and
not retried. Claims of crashed jobs (no result after --stale-hours) are released at start-up.

    python pce_tsunami.py -n 5000 --workers 8                   # run the design (resumable)
    python pce_analyze.py                                       # fit the PCE, statistics, Sobol, compare with MC
    (cluster: ../../run_pce.sh)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "monte_carlo"))
sys.path.insert(0, str(HERE))
import mc_store                                                 # noqa: E402
import mc_tsunami as MC                                         # noqa: E402  (Model, progress lines, summaries)
import pce_inputs as I                                          # noqa: E402
from tohoku import paths                                        # noqa: E402
from tohoku.constants import DOMAIN                             # noqa: E402

FILENAME = "pce_samples.bin"          # in PCE-RESULTS.ORDER.<order>.RES.<res>/ (tohoku.paths.pce_results)


def _claim(claims, i, tag):
    try:
        fd = os.open(claims / f"{i:05d}", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    os.write(fd, tag.encode())
    os.close(fd)
    return True


def _release_stale(claims, done, stale_hours):
    """Remove claims older than stale_hours whose point has no result (crashed jobs)."""
    now, n = time.time(), 0
    for f in claims.iterdir():
        try:
            if int(f.name) not in done and now - f.stat().st_mtime > stale_hours * 3600:
                f.unlink()
                n += 1
        except (ValueError, FileNotFoundError):
            pass
    return n


def _done_indices(path):
    if not (path.exists() and path.stat().st_size):
        return set()
    _, rec = mc_store.read(path)
    return set(rec["design_idx"].astype(int).tolist())


def _worker_loop(wid, kw, nthreads, cfg, path, stop_at, job, task, session, progress_every, counters, tag):
    import numba
    numba.set_num_threads(nthreads)
    t_setup = time.time()
    MC._M = M = MC.Model(**kw, verbose=(wid == 0))
    if progress_every:
        MC._watch_progress(wid, progress_every)
    X = I.design(cfg["n"], cfg["rule"], cfg["design_seed"])
    params = list(I.source(X[:1])) + ["design_idx"]
    dt = mc_store.record_dtype(params, len(M.names), M.t_grid.size)
    store = mc_store.Store(path, mc_store.make_header(cfg, M.names, M.t_grid, params, dt))
    claims = path.parent / "claims"
    print(f"[w{wid}] ready ({time.time() - t_setup:.0f} s setup)", flush=True)
    i, k, n_ok, n_fail, t_max, t_start = 0, 0, 0, 0, 0.0, time.time()
    while True:
        if stop_at and time.time() + 1.5 * t_max + 60 > stop_at:
            print(f"[w{wid}] stopping: not enough time left for another run", flush=True)
            break
        while i < cfg["n"] and not _claim(claims, i, f"{tag} w{wid} {time.ctime()}\n"):
            i += 1
        if i >= cfg["n"]:
            print(f"[w{wid}] no design points left", flush=True)
            break
        s = I.source(X[i:i + 1])
        rec = np.zeros(1, dt)
        for name in dt.names:
            if rec[name].dtype.kind == "f":
                rec[name] = np.nan
        rec["job"], rec["task"], rec["session"], rec["worker"], rec["k"] = job, task, session, wid, k
        for p in params[:-1]:
            rec[p] = s[p][0]
        rec["design_idx"] = i
        t0 = time.time()
        label = f"point {i}"
        if progress_every:
            M.progress.update(label=label, t0=t0, next=t0 + progress_every)
        try:
            r = M.run(M.displacement(s, 0), cfg["arrival_thresh"])
            for q in mc_store.QOIS:
                rec[q] = r[q]
            rec["ok"], status = 1, "ok"
            n_ok += 1
        except Exception as e:                                   # a failed run must not kill the job
            rec["error"] = str(e).encode()[:120]
            status, n_fail = f"FAILED: {e}", n_fail + 1
        rec["runtime"] = time.time() - t0
        store.append(rec)
        with counters[0 if rec["ok"][0] else 1].get_lock():
            counters[0 if rec["ok"][0] else 1].value += 1
        t_max = max(t_max, float(rec["runtime"][0]))
        rate = (n_ok + n_fail) / (time.time() - t_start) * 3600
        print(f"[w{wid}] {label}: {status}  ({rec['runtime'][0]:.0f} s; worker: {n_ok} ok, {n_fail} failed, "
              f"{rate:.1f}/h)", flush=True)
        i, k = i + 1, k + 1
    store.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=5000, help="number of design points")
    ap.add_argument("--rule", choices=["lhs", "sobol", "random"], default="lhs", help="experimental design")
    ap.add_argument("--design-seed", type=int, default=0)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--res", type=int, default=3, help="grid spacing in arc-minutes")
    ap.add_argument("--order", type=int, choices=[1, 2], default=1,
                    help="spatial order: 1 = first order, 2 = MUSCL (minmod) reconstruction")
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--ts-dt", type=float, default=60.0, help="time spacing of stored gauge series [s]")
    ap.add_argument("--bc", choices=["flather", "out"], default="flather", help="open boundary condition")
    ap.add_argument("--arrival-thresh", type=float, default=0.1, help="|eta| defining arrival [m]")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (numba threads split between them)")
    ap.add_argument("--stop-at", type=float, default=0.0, help="unix time after which no new run is started")
    ap.add_argument("--stale-hours", type=float, default=6.0,
                    help="claims without a result older than this are from crashed jobs and are released")
    ap.add_argument("--progress-every", type=float, default=600, help="s between progress lines of a run (0: off)")
    ap.add_argument("--summary-every", type=float, default=900, help="s between job summaries")
    ap.add_argument("--out", default=None, help=f"folder of the common file {FILENAME} "
                    "(default: PCE-RESULTS.ORDER.<order>.RES.<res> in this folder)")
    args = ap.parse_args()

    out = Path(args.out) if args.out else paths.pce_results(args.order, args.res)
    (out / "claims").mkdir(parents=True, exist_ok=True)
    path = out / FILENAME
    cfg = {k: getattr(args, k) for k in ("n", "rule", "design_seed", "hours", "res", "order", "cfl", "ts_dt",
                                         "arrival_thresh", "bc")}
    cfg.update(method="pce", mode="tohoku", mw=None, domain=list(DOMAIN), inputs=I.NAMES)
    cfg = json.loads(json.dumps(cfg))
    if path.exists() and path.stat().st_size:
        h = mc_store.read_header(path)
        stored = mc_store.legacy_config(h["config"])
        if stored != cfg:
            diff = {k: (stored.get(k), v) for k, v in cfg.items() if stored.get(k) != v}
            sys.exit(f"{path} was written with other settings (stored, requested): {diff}\nuse another --out")
    done = _done_indices(path)
    stale = _release_stale(out / "claims", done, args.stale_hours)
    n_claimed = len(list((out / "claims").iterdir()))
    job, task = MC._job_keys()
    session = int.from_bytes(os.urandom(4), "little") >> 1
    cores = int(os.environ.get("NSLOTS", os.cpu_count() or 1))
    W = max(1, args.workers)
    nth = max(1, cores // W)
    tag = f"{os.uname().nodename} job {job}.{task}"
    print(f"{path}: design {args.rule} n = {args.n}, {len(done)} done, {n_claimed - len(done)} running elsewhere "
          f"or crashed, {stale} stale claim(s) released; {tag}: {W} worker(s) x {nth} thread(s)", flush=True)
    if args.stop_at:
        print(f"no new runs after {time.ctime(args.stop_at)}", flush=True)
    kw = dict(res=args.res, hours=args.hours, cfl=args.cfl, ts_dt=args.ts_dt, bc=args.bc, order=args.order)

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    counters = (ctx.Value("q", 0), ctx.Value("q", 0))
    wargs = lambda w: (w, kw, nth, cfg, path, args.stop_at, job, task, session, args.progress_every, counters, tag)
    procs = [ctx.Process(target=_worker_loop, args=wargs(w)) for w in range(W)]
    for p in procs:
        p.start()
    t_start, next_summary = time.time(), time.time() + args.summary_every
    while any(p.is_alive() for p in procs):
        time.sleep(5)
        if time.time() >= next_summary or not any(p.is_alive() for p in procs):
            next_summary = time.time() + args.summary_every
            MC._summary(path, counters, t_start, args.stop_at, sum(p.is_alive() for p in procs))
    bad = [w for w, p in enumerate(procs) if p.exitcode]
    if bad:
        print(f"WARNING: worker(s) {bad} exited with an error (see above)", flush=True)
    _, rec = mc_store.read(path)
    print(f"done -> {path}: {int(rec['ok'].sum())} ok, {int((rec['ok'] == 0).sum())} failed of {args.n} "
          f"design points", flush=True)


if __name__ == "__main__":
    main()
