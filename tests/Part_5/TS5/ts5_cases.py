"""Four-level TS5 problem definitions, preserving the original driver physics."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from CLAW import LinearAdvectionDiffusion, NavierStokes
from mesh import build_cartesian_mesh, build_uniform_cartesian_mesh
from RiemannSolvers import RiemannSolver
from TimeStepping import TimeStepper

CASES = {
    "T7": dict(levels=(25, 50, 100, 200), parameters=(0.001,), end_time=4.0,
               cfl=0.4, flux="rusanov", slope="minmod", field="q"),
    "T23": dict(levels=(10, 20, 40, 80), parameters=(100, 1000), end_time=60.0,
                cfl=0.8, flux="hll", slope="unlim_MUSCL", field="speed"),
    "T24": dict(levels=(10, 20, 40, 80), parameters=(1000, 10000), end_time=40.0,
                cfl=0.4, flux="hll", slope="minmod", field="u_x"),
}
STRETCH = 3.0
GAMMA, PR = 1.4, 0.72


def mesh_shape(case, n):
    return (n, 2 * n) if case == "T24" else (n, n)


def parameter_label(case, value):
    return f"nu={value:g}" if case == "T7" else f"Re={value:g}"


def run_directory(output, case, parameter, n):
    nx, ny = mesh_shape(case, n)
    label = f"nu{parameter:.0e}" if case == "T7" else f"Re{parameter:g}"
    return output / case / label / f"n{nx}x{ny}"


def plate_label(face):
    if np.all(np.abs(face[0] + 0.25) < 1e-12):
        return 1
    if np.all(np.abs(face[1]) < 1e-12):
        return 2 if np.all(face[0] <= 1e-12) else 3
    return 4


class TS5Stepper(TimeStepper):
    """Include the viscous NS limit and stop if an evolved state is invalid."""

    def compute_minimum_dt(self):
        advective_dt = super().compute_minimum_dt()
        if not isinstance(self.claw, NavierStokes):
            return advective_dt
        nu = self.claw.effective_viscosity(self.claw.Q)
        diffusive_rate = np.max(np.sum(2.0 * nu / self.claw.mesh.cell_widths**2, axis=0))
        # Sum of separate maxima is a conservative bound on max(adv + diff).
        return self.cfl / (self.cfl / advective_dt + diffusive_rate)

    def advance_time_step(self, dt):
        super().advance_time_step(dt)
        if not np.isfinite(self.claw.Q).all():
            raise ValueError("Non-finite evolved solution")
        if isinstance(self.claw, NavierStokes):
            rho, _, _, pressure = self.claw._prim(self.claw.Q)
            if np.any(rho <= 0) or np.any(pressure <= 0):
                raise ValueError("Non-positive evolved density or pressure")


def build(case, parameter, n):
    nx, ny = mesh_shape(case, n)
    config = CASES[case]
    if case == "T7":
        mesh = build_uniform_cartesian_mesh([-1., -1.], [1., 1.], [nx, ny])
        def beta(x, y):
            return np.array([np.sin(np.pi*x)*np.cos(np.pi*y),
                             -np.cos(np.pi*x)*np.sin(np.pi*y)])
        claw = LinearAdvectionDiffusion(mesh, beta=beta, nu=parameter)
        claw.set_initial_condition(lambda x, y: np.exp(-((x-.2)**2 + (y-.2)**2)/.2))
        bc = {1: ("nbc", 0.), 2: ("dbc", 0.), 3: ("nbc", 0.), 4: ("nbc", 0.)}
    else:
        if case == "T23":
            mesh = build_uniform_cartesian_mesh([0., 0.], [1., 1.], [nx, ny])
            velocity, initial_velocity = 0.1, [0., 0.]
            bc = {label: ("stickwall", [0., 0.]) for label in (1, 2, 3)}
            bc[4] = ("stickwall", [velocity, 0.])
        else:
            if n % 5:
                raise ValueError("T24 requires nx divisible by 5 to put a node at the plate leading edge x=0")
            x = np.linspace(-.25, 1., nx + 1)
            s = np.linspace(0., 1., ny + 1)
            y = .25 * np.expm1(STRETCH * s) / np.expm1(STRETCH)
            mesh = build_cartesian_mesh([x, y], boundary_labels=plate_label)
            velocity, initial_velocity = 0.3, [0.3, 0.]
            bc = {1: ("subin", (1., velocity, 0.)), 2: ("slipwall", None),
                  3: ("stickwall", [0., 0.]), 4: ("subout", 1. / GAMMA)}
        claw = NavierStokes(mesh, gamma=GAMMA, mu=velocity / parameter, Pr=PR)
        claw.set_state(1., initial_velocity, 1. / GAMMA)
    solver = RiemannSolver(claw, type=config["flux"], p=2,
                           slope_method=config["slope"], bc=bc)
    return TS5Stepper(claw, solver, type="rk4", cfl=config["cfl"])


def settings(case, parameter, n, end_time):
    config = CASES[case]
    nx, ny = mesh_shape(case, n)
    return dict(version=1, case=case, parameter=parameter, nx=nx, ny=ny, p=2,
                end_time=end_time, cfl=config["cfl"], flux=config["flux"],
                slope=config["slope"], integrator="rk4", viscous_dt=True,
                stretch=STRETCH if case == "T24" else None)
