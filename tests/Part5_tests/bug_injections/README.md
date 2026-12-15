# Part 5 bug-injection demonstration

Run from the repository root:

```bash
python3 tests/Part5_tests/bug_injections/test_bug_injection.py
```

Each check first requires its existing target test to pass on a healthy
temporary copy of `src/`. It then changes one production code statement in
that copy and runs the same test with unchanged assertions. `FV_SRC` directs
each subprocess to the temporary source tree. The runner requires an assertion
failure with the expected numerical diagnostic. An import error, crash,
timeout, or a mutant that still passes fails the demonstration. Temporary
copies are removed automatically; production source is never edited.

## Uniform-mesh linear face-gradient unit test

Target: `LinearFaceGradientTests.test_uniform_interior_faces` in
`tests/Part5_tests/unit/test_face_gradients.py`.

In `RiemannSolvers.py`, change the normal secant in the face-gradient correction:

```python
# Healthy
corr = (qr - Q) / (0.5 * (hl + hr)) - np.einsum("mdk,dk->mk", gavg, n)
# Injected bug
corr = (qr - Q) / (hl + hr) - np.einsum("mdk,dk->mk", gavg, n)
```

On a uniform mesh, `hl = hr = h`. For a linear field with gradient `b`,
the neighboring states obey `qr - Q = h (b dot n)`. The correct secant is
therefore `b dot n`, but the broken secant is `(b dot n)/2`. Since the correction
replaces the normal component of the averaged gradient, the final normal
derivative is halved. Tangential derivatives retain their healthy values.

Verified result: the healthy test passes; the mutant fails all four normal
face subtests with relative error `0.5`. Maximum absolute gradient errors are
`0.2` on x faces and `0.175` on y faces, exceeding the `1e-12` tolerance.

## T6 analytical steady-state regression at nu = 0.1

Target: `T6SteadyRegressionTests.test_coarse_solution_matches_analytical_steady_state`
in `tests/Part5_tests/regressions/test_t6_steady.py`.

In the `ScalarCLAW` constructor in `CLAW.py`, change:

```python
# Healthy
self.nu = self.eval_at_cell_centers(nu) if callable(nu) else nu
# Injected bug
self.nu = 0.5 * (self.eval_at_cell_centers(nu) if callable(nu) else nu)
```

The requested coefficient remains `nu = 0.1`, but the solver receives an
effective coefficient of `0.05`. This changes the equation from
`q_t + q_x = 0.1 q_xx` to `q_t + q_x = 0.05 q_xx`.
For boundary values `q(0)=0` and `q(1)=1`, the analytical steady solution is

```text
q_s(x; nu) = [exp((x-1)/nu) - exp(-1/nu)] / [1 - exp(-1/nu)].
```

Halving `nu` changes this profile and narrows the boundary layer. The original
test still compares against exact cell averages of the `nu = 0.1` solution
on 20 cells at `T = 8`.

Verified result: the healthy test passes. The mutant reaches the discrete
steady-state residual tolerance but fails both analytical-solution checks:

| Quantity | Mutant error | Allowed maximum |
| --- | --- | --- |
| L1 | 0.0554352 | 0.01 |
| Linf | 0.286929 | 0.05 |

The inner `FAILED` reports show the intended bug detection. The final outer
`Ran 2 tests ... OK` and exit status zero mean the demonstration succeeded.
Run either check individually by appending its name:

```bash
python3 tests/Part5_tests/bug_injections/test_bug_injection.py Part5BugInjectionTests.test_uniform_linear_face_gradient_catches_wrong_center_distance
python3 tests/Part5_tests/bug_injections/test_bug_injection.py Part5BugInjectionTests.test_t6_regression_catches_halved_diffusion_coefficient
```
