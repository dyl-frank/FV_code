# Part 3 bug-injection demonstration

Run from the repository root:

```bash
python3 tests/Part3_tests/bug_injections/test_bug_injection.py
```

The runner executes each existing test against a healthy temporary copy of
`src/`, requires it to pass, injects the bug into that copy, and executes the
same test with its original assertions. `FV_SRC` directs each subprocess to the
temporary source tree. The runner requires an assertion failure with the
expected numerical diagnostic; an import error, crash, timeout, or a mutant
that still passes makes the demonstration fail. Temporary copies are removed
automatically, and production source is never edited.

| Target test | Injected bug in `Reconstruct.py` | Observed detection |
| --- | --- | --- |
| `LinearReconstructionTests.test_uniform_interior_linear_exactness` in `tests/Part3_tests/unit/test_reconstruction.py` | Change both face displacements from `0.5 * width * slope` to `0.25 * width * slope`, halving the reconstructed slope. | All four face subtests fail the `1e-12` absolute tolerance. Maximum absolute errors are `0.0125` on x faces and `0.035` on y faces. |
| `T1AccuracyRegressionTests.test_coarse_grid_observed_l1_order_at_least_1_9` in `tests/Part3_tests/regressions/test_t1_accuracy.py` | Change `if p == 1:` to `if p in (1, 2):`, incorrectly sending second-order requests through piecewise-constant reconstruction. | Observed L1 order drops to `0.744062`, below the required `1.9`. Errors on 25 and 50 cells are approximately `0.3477422` and `0.2076215`. |

Both healthy runs passed and both injected bugs were caught when verified.
The inner `FAILED` reports show the intended detection. The final outer
`Ran 2 tests ... OK` and exit status zero mean the demonstration succeeded.
Each check can also be run separately by appending its name:

```bash
python3 tests/Part3_tests/bug_injections/test_bug_injection.py Part3BugInjectionTests.test_linear_field_unit_test_catches_halved_slope
python3 tests/Part3_tests/bug_injections/test_bug_injection.py Part3BugInjectionTests.test_accuracy_regression_catches_first_order_reconstruction
```
