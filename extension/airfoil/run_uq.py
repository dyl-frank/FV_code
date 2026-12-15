"""Run the airfoil UQ study end to end on this machine: pilot -> Monte Carlo -> PCE.

    python run_uq.py                       # 100 MC samples + 100 PCE points on nref 3
    python run_uq.py -n 100 --nref 2       # cheaper mesh
    python run_uq.py --skip-pilot          # go straight to the studies

1. Pilot: one solve at the hardest corner of the input space (highest Mach, lowest gamma,
   thickness + 3 sd). It must converge within --max-iter, otherwise the strong-shock samples
   would be dropped as unconverged and bias the statistics. Its time gives a run-time estimate.
2. Monte Carlo (airfoil_mc.py), topped up to -n samples in MC-RESULTS.NREF.<nref>/.
3. PCE (airfoil_pce.py), topped up to -n LHS points in PCE-RESULTS.NREF.<nref>/. Run after
   MC so the PCE is validated against the MC samples on the same mesh.

Existing results are kept: only the missing runs are done, so an interrupted run can simply be
restarted. Results written with other solver settings make the driver stop before solving.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import airfoil_inputs as inp
import airfoil_model as model
import airfoil_runs as runs

STUDIES = (("MC", "airfoil_mc.py", "mc_samples.npz"),
           ("PCE", "airfoil_pce.py", "pce_design.npz"))
SOLVER_KEYS = ("nref", "tol", "max_iter", "cfl")


def hardest_case():
    x = {}
    for name, kind, (a, b) in inp.INPUTS:
        x[name] = {"mach": b, "gamma": a}.get(name, a + 3 * b if kind == "normal" else b)
    return x


def existing(kind, fname, settings):
    """Number of runs already stored; exits if they were made with other solver settings."""
    path = runs.results_dir(kind, settings["nref"]) / fname
    if not path.exists():
        return 0
    data = runs.load(path)
    old = json.loads(data["meta"])
    diff = {k: (old.get(k), settings[k]) for k in SOLVER_KEYS if old.get(k) != settings[k]}
    if diff:
        sys.exit(f"{path} has other solver settings (stored, requested): {diff}\n"
                 f"Use the same options, or move that folder away.")
    return len(data["ok"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=100, help="total runs per study (default 100)")
    ap.add_argument("--skip-pilot", action="store_true")
    ap.add_argument("--max-degree", type=int, default=4, help="highest PCE degree tried")
    runs.add_model_args(ap)
    ap.set_defaults(nref=3)
    args = ap.parse_args()
    settings = dict(nref=args.nref, tol=args.tol, max_iter=args.max_iter, cfl=args.cfl)

    todo = {kind: max(args.n - existing(kind, fname, settings), 0) for kind, _, fname in STUDIES}
    print(f"nref {args.nref}, tol {args.tol:g}, max_iter {args.max_iter}, {args.workers} workers; "
          f"runs to do: " + ", ".join(f"{k} {v}" for k, v in todo.items()))

    if not args.skip_pilot and any(todo.values()):
        x = hardest_case()
        print(f"\npilot at the hardest corner {x} ...", flush=True)
        q, _ = model.run_case(x["mach"], x["gamma"], x["thickness"], nref=args.nref,
                                 tol=args.tol, max_iter=args.max_iter, cfl=args.cfl)
        print(f"pilot: {q['iterations']} iterations, {q['seconds']:.0f} s, "
              f"converged {q['converged']}, c_d {q['cd']:.4f}, x_shock {q['x_shock']:.3f}")
        if not q["converged"]:
            sys.exit(f"The pilot did not converge in {args.max_iter} iterations: "
                     f"rerun with a larger --max-iter.")
        waves = sum(-(-v // args.workers) for v in todo.values())
        print(f"estimated time for the studies: ~{waves * q['seconds'] / 60:.0f} min "
              f"(upper bound: every run as hard as the pilot)")

    common = ["--nref", str(args.nref), "--tol", str(args.tol), "--max-iter", str(args.max_iter),
              "--cfl", str(args.cfl), "--workers", str(args.workers)]
    t0 = time.time()
    for kind, script, _ in STUDIES:
        extra = ["--max-degree", str(args.max_degree)] if kind == "PCE" else []
        mode = ["-n", str(todo[kind])] if todo[kind] else ["--analyze-only"]
        print(f"\n===== {kind}: {'running ' + str(todo[kind]) + ' new' if todo[kind] else 'complete, analyzing'} =====",
              flush=True)
        subprocess.run([sys.executable, str(HERE / script), *mode, *common, *extra], check=True)

    print(f"\ndone in {(time.time() - t0) / 60:.1f} min. Figures and tables:")
    for kind, _, _ in STUDIES:
        print(f"  {runs.results_dir(kind, args.nref)}")


if __name__ == "__main__":
    main()
