"""T1 (section 3.1): 1D linear advection, beta = 1, q0 = sin(2 pi x), periodic on (0, 1), T = 1.

Run from the repository root:
    python tests/P3.1/test.py            # run the tests, then the convergence study (+ plots)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.CLAW import LinearAdvectionDiffusion      # noqa: E402
from src.InputHandler import Input                 # noqa: E402
from src.mesh import build_1d_cartesian_mesh       # noqa: E402
from src.OutputHandler import OutputHandler        # noqa: E402
from src.RiemannSolvers import RiemannSolvers      # noqa: E402
from src.TimeStepping import TimeStepper           # noqa: E402

BETA = 1.0
T_END = 1.0


def ic(x):
    return np.sin(2.0 * np.pi * x)


def exact_cell_averages(edges, t):
    """Exact cell averages of q(x, t) = sin(2 pi (x - beta t))."""
    a, b = edges[:-1] - BETA * t, edges[1:] - BETA * t
    return (np.cos(2.0 * np.pi * a) - np.cos(2.0 * np.pi * b)) / (2.0 * np.pi * (b - a))


def run_T1(N, integrator="rk3", cfl=0.5, flux="hll", T=T_END, callback=None):
    inp = Input(n_vars=1, T=T, cfl=cfl, integrator=integrator, p=1, bc="periodic")
    mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, N + 1))
    claw = LinearAdvectionDiffusion(inp, mesh, beta=[BETA])
    claw.set_initial_condition(ic)
    stepper = TimeStepper(claw, RiemannSolvers(claw, flux), type=inp.integrator, cfl=inp.cfl, p=inp.p, bc=inp.bc)
    stepper.run(inp.T, callback=callback)
    return mesh, claw, stepper


def l1_error(mesh, Q, t):
    return float(np.sum(mesh.dV * np.abs(Q[0] - exact_cell_averages(mesh.edges[0], t))))


# ----------------------------------------------------------------------------
# Unit tests
# ----------------------------------------------------------------------------
def _advection_claw(N=8):
    mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, N + 1))
    return LinearAdvectionDiffusion(Input(n_vars=1), mesh, beta=[BETA])


def test_flux_consistency():
    """F(u, u, n) = f(u) n for random states and both normal directions."""
    rng = np.random.default_rng(0)
    claw = _advection_claw()
    for method in ("hll", "rusanov"):
        rs = RiemannSolvers(claw, method)
        for sgn in (1.0, -1.0):
            n = np.array([sgn]).reshape(1, 1)
            u = rng.standard_normal((1, 20))
            assert np.allclose(rs.solve_F(u, u, n), claw.flux_normal(u, n), atol=1e-14)


def test_flux_conservation():
    """F(uL, uR, n) = -F(uR, uL, -n)."""
    rng = np.random.default_rng(1)
    claw = _advection_claw()
    for method in ("hll", "rusanov"):
        rs = RiemannSolvers(claw, method)
        n = np.array([1.0]).reshape(1, 1)
        uL, uR = rng.standard_normal((2, 1, 20))
        assert np.allclose(rs.solve_F(uL, uR, n), -rs.solve_F(uR, uL, -n), atol=1e-14)


def test_hll_is_upwind():
    """For beta > 0 the flux through a face with n = +e_x takes the left state, and vice versa."""
    rng = np.random.default_rng(2)
    claw = _advection_claw()
    rs = RiemannSolvers(claw, "hll")
    uL, uR = rng.standard_normal((2, 1, 20))
    assert np.allclose(rs.solve_F(uL, uR, np.ones((1, 1))), BETA * uL, atol=1e-14)
    assert np.allclose(rs.solve_F(uL, uR, -np.ones((1, 1))), -BETA * uR, atol=1e-14)


def test_time_integrator_order():
    """Each integrator reaches its design order on y' = -y via a fake residual."""
    expected = {"euler": 1.0, "rk3": 3.0, "rk4": 4.0}
    claw = _advection_claw(N=1)
    for name, order in expected.items():
        errs = []
        for nsteps in (20, 40):
            claw.set_initial_condition(np.ones((1, 1)))
            st = TimeStepper(claw, RiemannSolvers(claw), type=name, dt=1.0 / nsteps)
            st.R = lambda Q: -Q
            st.run(1.0)
            errs.append(abs(claw.Q[0, 0] - np.exp(-1.0)))
        rate = np.log2(errs[0] / errs[1])
        assert rate > order - 0.1, f"{name}: observed order {rate:.2f}"


def test_discrete_conservation():
    """sum_i Q_i dV_i is constant to round-off on the periodic problem."""
    N = 32
    Q0 = np.sin(2.0 * np.pi * (np.arange(N) + 0.5) / N) + 0.3   # nonzero mean so the check is not trivial
    mesh = build_1d_cartesian_mesh(np.linspace(0.0, 1.0, N + 1))
    claw = LinearAdvectionDiffusion(Input(n_vars=1), mesh, beta=[BETA])
    claw.set_initial_condition(Q0)
    total0 = np.sum(mesh.dV * claw.Q[0])
    drift = []
    st = TimeStepper(claw, RiemannSolvers(claw), type="rk3", cfl=0.5)
    st.run(0.3, callback=lambda t, Q: drift.append(abs(np.sum(mesh.dV * Q[0]) - total0)))
    assert max(drift) < 1e-13, f"mass drift {max(drift):.2e}"


# ----------------------------------------------------------------------------
# Regression tests
# ----------------------------------------------------------------------------
# Stored L1 errors at T = 1 (SSP-RK3, CFL 0.5, HLL). Two-sided check: a change that makes the
# error *smaller* (e.g., the upwind flux silently replaced by a central one) is also a regression.
T1_REGRESSION_L1 = {32: 2.9220e-01, 64: 1.6869e-01}
T1_REGRESSION_RTOL = 1e-3


def test_T1_regression():
    for N, ref in T1_REGRESSION_L1.items():
        mesh, claw, _ = run_T1(N)
        err = l1_error(mesh, claw.Q, T_END)
        assert abs(err - ref) <= T1_REGRESSION_RTOL * ref, f"N={N}: L1 error {err:.4e} vs stored {ref:.4e}"


def test_T1_first_order():
    """Observed order between two moderately fine grids is close to 1."""
    errs = []
    for N in (128, 256):
        mesh, claw, _ = run_T1(N)
        errs.append(l1_error(mesh, claw.Q, T_END))
    e1, e2 = errs
    rate = np.log2(e1 / e2)
    assert rate > 0.85, f"observed order {rate:.2f}"


# ----------------------------------------------------------------------------
# Convergence study / plots
# ----------------------------------------------------------------------------
OUTPUT_FILE = Path(__file__).resolve().parent / "output" / "T1.h5"


def convergence_study(Ns=(32, 64, 128, 256, 512, 1024), integrator="rk3", cfl=0.5, plot=True, path=OUTPUT_FILE):
    """Run T1 on each grid, save everything to `path` (HDF5), and plot it unless plot=False.

    Re-plot later without re-running:  plot_h5("tests/P3.1/output/T1.h5")
    """
    out = OutputHandler(path, title="T1: 1D linear advection, sine wave", case="T1",
                        integrator=integrator, cfl=cfl, flux="hll", p=1)
    rows = []
    for N in Ns:
        mesh, claw, st = run_T1(N, integrator=integrator, cfl=cfl)
        err = l1_error(mesh, claw.Q, T_END)
        rows.append((N, st.nsteps, err))
        out.write_run(f"N{N}", mesh, claw.Q, st.t, N=N, nsteps=st.nsteps, l1_error=err)

    xf = np.linspace(0.0, 1.0, 1000)
    out.write_exact(xf, np.sin(2.0 * np.pi * (xf - BETA * T_END)), t=T_END)
    out.write_convergence([r[0] for r in rows], [r[2] for r in rows], nsteps=[r[1] for r in rows],
                          norm="L1", expected_order=1)

    print(f"\nT1 convergence ({integrator}, CFL 0.5, HLL/upwind, p=1), L1 error at T={T_END}")
    print(f"{'N':>6} {'steps':>7} {'L1 error':>12} {'rate':>6}")
    for i, (N, ns, e) in enumerate(rows):
        rate = "" if i == 0 else f"{np.log(rows[i-1][2] / e) / np.log(N / rows[i-1][0]):6.2f}"
        print(f"{N:>6} {ns:>7} {e:12.4e} {rate:>6}")

    print(f"data written to {path}")

    if plot:
        for f in out.plot():
            print(f"wrote {f}")
    return rows


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {t.__name__}: {exc}")
    convergence_study()
    sys.exit(1 if failed else 0)
