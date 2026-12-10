"""Monte Carlo uncertainty quantification of tsunami wave height at gauge locations.

Source uncertainty: the single-patch Okada fault parameters are drawn from the priors in
tohoku/priors.py (potency, length, width, strike, dip, rake, edge depth and
position). Each sample gives an initial sea-surface displacement (Okada 1985), which is
propagated with the shallow-water model of tohoku/model.py (same setup as
../tsunami/tsunami.py). Gauge time series are recorded every time step and reduced to
quantities of interest (QoI).

All samples of all jobs go into ONE file, MC-RESULTS.ORDER.<order>.RES.<res>/mc_samples.bin
(format: mc_store.py), one
record per sample: the source parameters, the seed keys and, per gauge,
    eta_max, eta_min   max / min surface elevation [m]
    amp                eta_max - eta_min (peak-to-trough wave height) [m]
    t_arrival          first time |eta| > --arrival-thresh [s] (NaN if never)
    eta_ts             eta resampled on a regular time grid (--ts-dt)
Failed samples are kept too (ok = 0, with the error message), so failures can be counted.

Any number of jobs, on any nodes, at the same time or later, can add to the same file: give them
the same settings. Each sample is drawn from its own seed stream, keyed by base seed, batch job
id, array task id, a random session number per run, worker and sample number, so no two
jobs, runs or workers draw the same samples.

Usage (from this folder):
    python mc_tsunami.py -n 200 --hours 3 --res 3 --workers 8        # 200 samples
    python mc_tsunami.py --stop-at $(( $(date +%s) + 3600 )) --workers 8   # as many as fit in an hour
    (cluster: ../../run_mc.sh)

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
from tohoku.constants import DOMAIN                                  # noqa: E402
import mc_store                                                      # noqa: E402
from tohoku.gauges import all_gauges                                 # noqa: E402
from tohoku.sources import sample_displacement                       # noqa: E402


class Model:
    """Domain and solver built once per process; `run(s, i)` simulates prior sample i."""

    def __init__(self, res=3, hours=3.0, cfl=0.4, ts_dt=60.0, bc="flather", gauges=None, verbose=True, order=1):
        from tohoku.model import Domain, TsunamiModel
        self.hours = hours
        self.dom = Domain(res)
        self.model = TsunamiModel(self.dom, gauges or all_gauges(), cfl=cfl, bc=bc, snapshots=False,
                                  verbose=verbose, order=order)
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


# ---------------------------------------------------------------- seeds and workers
# Every sample has its own random stream SeedSequence(seed, spawn_key=(job, task, session, worker, k)):
# job = batch job id, task = array task id, session = random number drawn once per run of
# mc_tsunami.py (a job restarted by the batch system keeps its job id, but gets a new session),
# worker = process number in the run, k = sample number of that worker. Different nodes, jobs,
# runs and workers therefore never share a stream. The keys are stored with each sample, so any
# sample can be redrawn with draw().

def _job_keys():
    def as_int(v):
        try:
            return int(v)
        except (TypeError, ValueError):
            return None
    job, task = as_int(os.environ.get("JOB_ID")), as_int(os.environ.get("SGE_TASK_ID"))
    if job is None:                                     # not a batch job: a random 62-bit id, unique in practice
        job = int.from_bytes(os.urandom(8), "little") >> 2
    return job, task or 0


def draw(cfg, job, task, session, worker, k):
    ss = np.random.SeedSequence(cfg["seed"], spawn_key=(job, task, session, worker, k))
    return priors.sample(1, mode=cfg["mode"], mw=cfg["mw"], seed=ss)


def _watch_progress(wid, every):
    """Print the simulated time of the running sample every `every` s of wall time (long samples)."""
    st, T_end = _M.model.stepper, _M.hours * 3600.0
    step = st.advance_time_step
    _M.progress = state = {"label": "", "t0": 0.0, "next": float("inf")}

    def advance(dt):
        step(dt)
        now = time.time()
        if now >= state["next"]:
            state["next"] = now + every
            el, frac = now - state["t0"], st._t / T_end
            left = f"~{el / frac * (1 - frac) / 60:.0f} min left" if frac > 0 else ""
            print(f"[w{wid}] sample {state['label']} running: t = {st._t:.0f} / {T_end:.0f} s "
                  f"({100 * frac:.0f}%), dt = {dt:.3g} s, {el / 60:.0f} min elapsed, {left}", flush=True)
    st.advance_time_step = advance                      # called once per time step by TimeStepper.run


def _worker_loop(wid, kw, nthreads, cfg, path, n_max, stop_at, job, task, session, progress_every=600,
                 counters=None):
    """One worker process: draw, run and append samples until n_max or stop_at."""
    global _M
    import numba
    numba.set_num_threads(nthreads)
    t_setup = time.time()
    _M = Model(**kw, verbose=(wid == 0))
    if progress_every:
        _watch_progress(wid, progress_every)
    print(f"[w{wid}] ready ({time.time() - t_setup:.0f} s setup)", flush=True)
    params = list(draw(cfg, 0, 0, 0, 0, 0))
    dt = mc_store.record_dtype(params, len(_M.names), _M.t_grid.size)
    store = mc_store.Store(path, mc_store.make_header(cfg, _M.names, _M.t_grid, params, dt))
    k = n_ok = n_fail = 0
    t_max, t_start = 0.0, time.time()
    while n_ok + n_fail < n_max:
        if stop_at and time.time() + 1.5 * t_max + 60 > stop_at:
            print(f"[w{wid}] stopping: not enough time left for another sample", flush=True)
            break
        s = draw(cfg, job, task, session, wid, k)
        rec = np.zeros(1, dt)
        for name in dt.names:
            if rec[name].dtype.kind == "f":
                rec[name] = np.nan
        rec["job"], rec["task"], rec["session"], rec["worker"], rec["k"] = job, task, session, wid, k
        for p in params:
            rec[p] = s[p][0]
        t0 = time.time()
        label = f"{job}.{task}.{session}.{wid}.{k}"
        if progress_every:
            _M.progress.update(label=label, t0=t0, next=t0 + progress_every)
        try:
            r = _M.run(_M.displacement(s, 0), cfg["arrival_thresh"])
            for q in mc_store.QOIS:
                rec[q] = r[q]
            rec["ok"], status = 1, "ok"
            n_ok += 1
        except Exception as e:                                   # a failed sample must not kill the run
            rec["error"] = str(e).encode()[:120]
            status = f"FAILED: {e}"
            n_fail += 1
        rec["runtime"] = time.time() - t0
        store.append(rec)
        if counters is not None:
            with counters[0 if rec["ok"][0] else 1].get_lock():
                counters[0 if rec["ok"][0] else 1].value += 1
        t_max = max(t_max, float(rec["runtime"][0]))
        rate = (n_ok + n_fail) / (time.time() - t_start) * 3600
        print(f"[w{wid}] sample {label}: {status}  ({rec['runtime'][0]:.0f} s; "
              f"worker: {n_ok} ok, {n_fail} failed, {rate:.1f}/h)", flush=True)
        k += 1
    store.close()


def _summary(path, counters, t_start, stop_at, alive):
    ok, failed = counters[0].value, counters[1].value
    el = time.time() - t_start
    rate = (ok + failed) / el * 3600 if el > 0 else 0.0
    total = mc_store.count(path) if path.exists() else 0
    line = (f"[job {time.strftime('%Y-%m-%d %H:%M')}] {el / 3600:.2f} h: this job {ok} ok, {failed} failed "
            f"({rate:.1f}/h, {alive} worker(s) running); {total} samples in {path.name}")
    if stop_at and alive:
        left = max(stop_at - time.time(), 0.0)
        line += f"; {left / 3600:.1f} h left, ~{ok + failed + rate * left / 3600:.0f} expected from this job"
    print(line, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=0, help="samples to run in this job (0: until --stop-at)")
    ap.add_argument("--seed", type=int, default=0, help="base seed, the same for all jobs of one results file")
    ap.add_argument("--mode", choices=["tohoku", "future"], default="tohoku")
    ap.add_argument("--mw", type=float, default=None, help="'future' mode only")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--res", type=int, default=3, help="grid spacing in arc-minutes")
    ap.add_argument("--order", type=int, choices=[1, 2], default=1,
                    help="spatial order: 1 = first order, 2 = MUSCL (minmod) reconstruction")
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--ts-dt", type=float, default=60.0, help="time spacing of stored gauge series [s]")
    ap.add_argument("--bc", choices=["flather", "out"], default="flather", help="open boundary condition")
    ap.add_argument("--arrival-thresh", type=float, default=0.1, help="|eta| defining arrival [m]")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (numba threads split between them)")
    ap.add_argument("--stop-at", type=float, default=0.0,
                    help="unix time after which no new sample is started (set from the job's wall-time limit)")
    ap.add_argument("--progress-every", type=float, default=600,
                    help="seconds between progress lines of a running sample (0: off)")
    ap.add_argument("--summary-every", type=float, default=900, help="seconds between job summaries")
    ap.add_argument("--out", default=None, help=f"folder of the common file {mc_store.FILENAME} "
                    "(default: MC-RESULTS.ORDER.<order>.RES.<res> in this folder)")
    args = ap.parse_args()
    if not args.n and not args.stop_at:
        ap.error("give -n or --stop-at")

    out = Path(args.out) if args.out else paths.mc_results(args.order, args.res)
    out.mkdir(exist_ok=True, parents=True)
    path = out / mc_store.FILENAME
    cfg = {k: getattr(args, k) for k in ("seed", "mode", "mw", "hours", "res", "order", "cfl", "ts_dt",
                                         "arrival_thresh", "bc")}
    cfg["domain"] = list(DOMAIN)
    cfg = json.loads(json.dumps(cfg))
    n_before = 0
    if path.exists() and path.stat().st_size:
        h, rec = mc_store.read(path)
        diff = mc_store.compare(h, dict(h, config=cfg))
        if diff:
            sys.exit(f"{path} was written with other settings (stored, requested): {diff['config']}\n"
                     f"use another --out")
        n_before = len(rec)
        del rec
    job, task = _job_keys()
    session = int.from_bytes(os.urandom(4), "little") >> 1
    cores = int(os.environ.get("NSLOTS", os.cpu_count() or 1))      # NSLOTS: slots granted by the batch system
    nth = max(1, cores // args.workers)
    W = args.workers
    n_max = [(args.n // W + (w < args.n % W)) if args.n else 10 ** 12 for w in range(W)]
    print(f"{path}: {n_before} samples so far; order {args.order}, res {args.res} arc-min; job {job} task {task} on "
          f"{os.uname().nodename}: session {session}, {W} worker(s) x {nth} thread(s), base seed {args.seed}", flush=True)
    if args.stop_at:
        print(f"no new samples after {time.ctime(args.stop_at)}", flush=True)
    kw = dict(res=args.res, hours=args.hours, cfl=args.cfl, ts_dt=args.ts_dt, bc=args.bc, order=args.order)
    if W <= 1:
        _worker_loop(0, kw, nth, cfg, path, n_max[0], args.stop_at, job, task, session, args.progress_every)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        counters = (ctx.Value("q", 0), ctx.Value("q", 0))           # this job: ok, failed
        procs = [ctx.Process(target=_worker_loop, args=(w, kw, nth, cfg, path, n_max[w], args.stop_at, job, task,
                                                        session, args.progress_every, counters))
                 for w in range(W)]
        for p in procs:
            p.start()
        t_start, next_summary = time.time(), time.time() + args.summary_every
        while any(p.is_alive() for p in procs):
            procs[0].join(timeout=5) if procs[0].is_alive() else time.sleep(5)
            if time.time() >= next_summary or not any(p.is_alive() for p in procs):
                next_summary = time.time() + args.summary_every
                _summary(path, counters, t_start, args.stop_at, sum(p.is_alive() for p in procs))
        bad = [w for w, p in enumerate(procs) if p.exitcode]
        if bad:
            print(f"WARNING: worker(s) {bad} exited with an error (see above)", flush=True)
    _, rec = mc_store.read(path)
    print(f"done -> {path}: {int(rec['ok'].sum())} ok, {int((rec['ok'] == 0).sum())} failed in total", flush=True)


if __name__ == "__main__":
    main()
