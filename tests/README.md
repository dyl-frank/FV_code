# Unit and regression tests: Parts 2-5

Run everything with one command from the repository root (`FV_code/`):

```bash
python run_tests.py              # all unit + regression tests, then bug injection
python run_tests.py --fast       # skip the bug-injection steps
python run_tests.py -v           # full output of every step instead of one line each
python run_tests.py --drivers    # additionally run the p3.x.py problem drivers (slow)
```

Convergence studies are not part of that command (`python tests/run_all.py --kind converg`).
Everything uses Python's built-in `unittest`; pytest is not required. Keep the supplied meshes in
`cfdedu_py/mesh/meshes/` for Part 4.

## What `run_tests.py` runs

| Step | Script | Content |
|---|---|---|
| 1 | `src/run_tests.py` | unit tests Parts 2-5, regressions T1, T4, T6, T8, T14, fast solver vs NumPy, bug injection (`src/mutation_tests.py`) |
| 2 | `tests/Part2_tests/test_part2.py` | fluxes, Jacobians, boundary functions, conservation, time-integrator order, T1/T8/T14/T11 regressions |
| 3 | `tests/Part3_tests/test_part3.py` | linear reconstruction |
| 4 | `tests/Part4_tests/test_part4.py` | meshes, unstructured = Cartesian, free stream, T21 conservation, T4/T21 regressions |
| 5 | `tests/unit/run_tests.py` | Part 3 (reconstruction, limiters, T2 total variation) and Part 5 (face gradients, viscous boundaries, manufactured viscous flux) unit tests |
| 6 | `tests/regressions/Part3/test_t1_accuracy.py`, `tests/regressions/Part5/test_t6_steady.py` | T1 order of accuracy (>= 1.9), T6 steady state |
| 7 | `tests/Part3_tests/bug_injections/`, `tests/Part5_tests/bug_injections/` | each runs a test on a healthy and on a bug-injected temporary copy of `src/` |

## Running one group or test

```bash
python tests/unit/run_tests.py Part3          # or Part5
python tests/Part2_tests/test_part2.py FluxTests JacobianTests
python tests/Part4_tests/test_part4.py RegressionTests
python src/run_tests.py -k Fast -v
python tests/unit/Part5/test_face_gradients.py LinearFaceGradientTests.test_uniform_interior_faces
```

A successful run ends with `OK` and exits with status zero.

## Convergence diagnostics (not in `run_tests.py`)

`tests/Part3_tests/unit/test_scalar_advection_convergence.py` and
`tests/Part3_tests/unit/test_euler_entropy_wave.py` report convergence rates and have no pass/fail
order threshold. `tests/Part3_tests/test_ts2_refinement.py`, `tests/Part3_tests/test_plot_ts2.py` and
`tests/Part5_tests/test_integrated_checks.py` check the TS2/TS4 refinement and plotting helpers;
the last one needs `post_processing_utilities/part5/integrated_checks.py`, which is not in the
repository.
