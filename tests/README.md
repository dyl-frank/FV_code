# Unit and regression tests: Parts 2–5

Run all commands from the repository root (`FV_code/`). The commands below
exclude refinement studies, convergence diagnostics, and order-of-accuracy tests,
except for the explicitly included Part 3 T1 accuracy regression.
They use Python's built-in `unittest`; pytest is not required.

## Setup

Use your existing project environment, or create one:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib
```

On systems where Python is named `python3`, substitute `python3` for `python`.
The test scripts add the source directory to the import path themselves.
Keep the supplied meshes in `cfdedu_py/mesh/meshes/` for Part 4.

## Part 2

Unit checks for fluxes, Jacobians/eigendecompositions, boundary conditions, and
discrete conservation:

```bash
python tests/Part2_tests/test_part2.py \
  FluxTests JacobianTests BoundaryTests ConservationTests
```

Stored-value regressions for T1, T8, T14, and the T11 lake-at-rest case:

```bash
python tests/Part2_tests/test_part2.py RegressionTests
```

These regression checks compare fixed-resolution results against stored values;
they do not run a convergence study. Keep the existing driver modules at
`tests/Part_3/TS1/P3.1/P3.1Converg.py`,
`tests/Part_3/TS1/P3.8/P3.8Converg.py`, and
`tests/Part_3/TS1/P3.14/P3.14Converg.py`: the regressions import their problem definitions
without running their convergence-study entry points.

The time-integrator order test is omitted because it measures convergence order.

## Part 3

Unit checks for linear reconstruction, limiters, boundary stencils, periodic
connectivity, and stepwise total-variation preservation:

```bash
python tests/Part3_tests/test_part3.py
python tests/Part3_tests/unit/test_reconstruction.py
python tests/Part3_tests/unit/test_limiters.py
python tests/Part3_tests/unit/test_t2_total_variation.py
```

The total-variation test reads the initial-condition definition from
`tests/Part_3/TS1/P3.2/p3.2.py`; it does not execute that driver.

T1 accuracy regression for periodic sine advection with unlimited MUSCL
reconstruction:

```bash
python tests/Part3_tests/regressions/test_t1_accuracy.py
```

This regression uses 25 and 50 cells and requires observed L1 order of at least
1.9. It is the included exception to the exclusion of convergence checks.

The scalar-advection and Euler entropy-wave convergence diagnostics and TS2
refinement/plotting tests are excluded. Avoid the general
`tests/run_tests.py Part3` command for this selection, since it includes the
convergence diagnostics.

## Part 4

Unit checks for mesh geometry/connectivity, equivalence between Cartesian and
unstructured meshes, free-stream preservation, and conservation:

```bash
python tests/Part4_tests/test_part4.py \
  MeshSanityTests UnstructuredEqualsCartesianTests ConservationTests
```

Stored-value regressions for the coarse unstructured T4 and T21 cases:

```bash
python tests/Part4_tests/test_part4.py RegressionTests
```

To run both sets together:

```bash
python tests/Part4_tests/test_part4.py
```

## Part 5

Run all Part 5 solver unit tests (face gradients, viscous boundary consistency,
and manufactured viscous fluxes):

```bash
python tests/run_tests.py Part5
```

Equivalently, run the modules individually:

```bash
python tests/Part5_tests/unit/test_face_gradients.py
python tests/Part5_tests/unit/test_viscous_boundary_consistency.py
python tests/Part5_tests/unit/test_viscous_flux_accuracy.py
```

Additional unit checks for saved geometry, weighted integrals, and zero-reference
handling, selecting only methods unrelated to refinement comparisons:

```bash
python tests/Part5_tests/test_integrated_checks.py \
  IntegratedChecks.test_nonuniform_saved_geometry_and_cell_order \
  IntegratedChecks.test_kinetic_energy_uses_density_and_volume \
  IntegratedChecks.test_zero_reference_does_not_invent_percentage
```

Fixed-resolution T6 regression against the analytical steady state:

```bash
python tests/Part5_tests/regressions/test_t6_steady.py
```

## Running one test and reading results

Append a class or `ClassName.test_method` to a direct test-script command, for
example:

```bash
python tests/Part5_tests/unit/test_face_gradients.py \
  LinearFaceGradientTests.test_uniform_interior_faces
```

A successful invocation ends with `OK` and exits with status zero. Failures and
errors exit with a nonzero status. Numerical diagnostics and temporary simulation
output may also be printed. No precomputed refinement-study outputs are needed
for the commands in this guide.
