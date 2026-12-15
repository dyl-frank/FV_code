"""Run four local boundary-layer refinements for P3.6, nu=0.01 and p=2.

    python tests/Part_5/TS4/P3.6/run_boundary_layer.py --list
    python tests/Part_5/TS4/P3.6/run_boundary_layer.py

Keep 47 uniform cells on [0, 0.925] at every level. Use 4, 8, 16, 32
uniform cells on [0.925, 1], halving only the boundary-layer spacing.
The coarsest spacing is approximately the uniform study's 1/50.
Use the original initial/boundary conditions, RK4, CFL=0.4, and T=4.
Save final solutions under boundary_layer/level_*/solution.npz and a CSV
of mesh settings and errors against exact cell averages. Layer L1/L2
errors are normalized by the layer volume, as global errors are by domain
volume. Use h_layer to assess local refinement; global mean h does not halve.
"""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parent))
from run_all import load_study

NU = 0.01
REFINE_START = 0.925
COARSE_CELLS = 47
LAYER_CELLS = (4, 8, 16, 32)


def mesh_nodes(layer_cells):
    """Join fixed coarse nodes to nested boundary-layer nodes at x=0.925."""
    coarse = np.linspace(0.0, REFINE_START, COARSE_CELLS + 1)
    layer = np.linspace(REFINE_START, 1.0, layer_cells + 1)
    return np.concatenate((coarse[:-1], layer))


def run_study(output_dir):
    study = load_study()
    from convergence import error_norms, exact_cell_averages

    end_time = study["CASES"][NU][1]
    exact = study["make_exact"](NU)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for level, layer_cells in enumerate(LAYER_CELLS, start=1):
        mesh = study["build_1d_cartesian_mesh"](mesh_nodes(layer_cells))
        claw = study["LinearAdvectionDiffusion"](mesh, beta=[1.0], nu=NU)
        claw.set_initial_condition(lambda x: x)
        solver = study["RiemannSolver"](
            claw, bc={1: ("dbc", 0.0), 2: ("dbc", 1.0)}, p=2)
        stepper = study["TimeStepper"](claw, solver, type="rk4", cfl=0.4)
        print(f"START level {level}: nu={NU:g}, p=2, cells={mesh.ncells}, "
              f"layer cells={layer_cells}, h_layer={(1 - REFINE_START) / layer_cells:g}",
              flush=True)
        start = time.perf_counter()
        final_time = stepper.run(T_end=end_time, output_dir=output_dir / f"level_{level}",
                                 output_times=[end_time])
        exact_q = exact_cell_averages(exact, final_time, mesh, claw.n_vars)
        if not np.isfinite(claw.Q).all():
            raise ValueError(f"Level {level}: non-finite final solution")
        global_errors = error_norms(claw.Q, exact_q, mesh.cell_volumes)
        layer = mesh.cell_centers[0] >= REFINE_START
        layer_errors = error_norms(claw.Q[:, layer], exact_q[:, layer], mesh.cell_volumes[layer])
        row = dict(level=level, nu=NU, p=2, refine_start=REFINE_START,
                   coarse_cells=COARSE_CELLS, layer_cells=layer_cells, total_cells=mesh.ncells,
                   h_coarse=REFINE_START / COARSE_CELLS,
                   h_layer=(1 - REFINE_START) / layer_cells, T=final_time,
                   elapsed_seconds=time.perf_counter() - start)
        for region, errors in (("global", global_errors), ("layer", layer_errors)):
            row.update({f"{region}_{norm}": float(value[0]) for norm, value in errors.items()})
        rows.append(row)
        with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"DONE level {level}: layer L2={row['layer_L2']:.6e}; "
              f"elapsed={row['elapsed_seconds']:.1f}s", flush=True)
    print(f"Completed four boundary-layer runs. Results: {output_dir.resolve()}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="show meshes without running")
    parser.add_argument("--out-dir", type=Path, default=CASE_DIR / "boundary_layer")
    args = parser.parse_args(argv)
    if args.list:
        for level, cells in enumerate(LAYER_CELLS, start=1):
            print(f"Level {level}: nu={NU:g}; p=2; coarse={COARSE_CELLS}; "
                  f"layer={cells}; total={COARSE_CELLS + cells}; "
                  f"h_layer={(1 - REFINE_START) / cells:g}")
        return 0
    run_study(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
