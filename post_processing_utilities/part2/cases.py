"""Problem definitions for the Section 5.2 studies (same data as the drivers in tests/P3.*).

Every solver and time stepper built here uses the compiled kernels of src/fast_solver.py."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "post_processing_utilities"))
from CLAW import Euler, LinearAdvectionDiffusion, QuasiOneDEuler, ShallowWater
from mesh import (build_1d_cartesian_mesh, build_cartesian_mesh, build_uniform_cartesian_mesh,
                  build_unstructured_mesh)
from fast_solver import FastRiemannSolver, FastTimeStepper

CFL = 0.4
GAMMA = 1.4


def solver_for(claw, **kwargs):
    """FastRiemannSolver, refusing to fall back silently to the NumPy loop."""
    solver = FastRiemannSolver(claw, **kwargs)
    assert solver._fast, f"no compiled kernel for {type(claw).__name__} with {kwargs}"
    return solver


def stepper_for(claw, solver, kind="rk4", cfl=CFL):
    return FastTimeStepper(claw, solver, type=kind, cfl=cfl)


def with_fast_solver(stepper, flux=None):
    """The same setup as a stepper built by a tests/P3.* script (which uses the NumPy classes),
    on the compiled kernels; flux replaces the script's Riemann solver."""
    old = stepper.riemann_solver
    solver = solver_for(stepper.claw, type=flux or old.type, bc=old.bc, p=old.p,
                        slope_method=old.slope_method)
    return stepper_for(stepper.claw, solver, stepper.type, stepper.cfl)


def load_converg(folder, script):
    """Import a tests/P3.*/ convergence script (its study only runs under __main__)."""
    name = script[:-3].replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests" / folder / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ====================================================================
# TS1: name -> (folder, script, levels, T, dt/h as a function of the module or None, variables)
# ====================================================================
TS1 = {
    "T1": ("P3.1", "P3.1Converg.py", [25, 50, 100, 200, 400, 800], 1.0, None, ["q"]),
    "T2": ("P3.2", "P3.2Converg.py", [100, 200, 400, 800, 1600, 3200], 2.0, None, ["q"]),
    "T3": ("P3.3", "P3.3Converg.py", [50, 100, 200, 400, 800, 1600], 1.0, None, ["q"]),
    "T4": ("P3.4", "P3.4Converg.py", [40, 80, 160, 320], 6.0 * np.sqrt(2.0), None, ["q"]),
    "T8": ("P3.8", "P3.8Converg.py", [100, 200, 400, 800, 1600, 3200], 0.4,
           lambda m: 0.4, ["q"]),
    "T10": ("P3.10", "P3.10Converg.py", [100, 200, 400, 800, 1600, 3200], 2.0,
            lambda m: 0.4 / m.MAX_SPEED, ["rho", "rho_v"]),
    "T14": ("P3.14", "P3.14Converg.py", [100, 200, 400, 800, 1600, 3200], 0.2,
            lambda m: 0.4 / m.MAX_SPEED, ["rho", "rho_v", "rho_E"]),
    "T16": ("P3.16", "p3.16Converg.py", [40, 80, 160, 320], 5.0 * np.sqrt(5.0),
            lambda m: m.DT_OVER_H, ["rho", "rho_v1", "rho_v2", "rho_E"]),
}


# Riemann solvers compared in the TS1 convergence studies, and the one each test script uses (its
# solutions are the ones plotted)
SOLVERS = {"rusanov": "Rusanov", "hll": "HLL"}
TS1_FLUX = {name: "hll" if name in ("T10", "T14", "T16") else "rusanov" for name in TS1}


def ts1_module(name):
    return load_converg(*TS1[name][:2])


def ts1_builder(name, flux=None):
    mod = ts1_module(name)
    # T4 and T16 define build(n) directly
    build = mod.build if name in ("T4", "T16") else mod.make_build(1)
    return lambda n: with_fast_solver(build(n), flux)


# ====================================================================
# TS2
# ====================================================================
def _integral(claw, f):
    return float(np.sum(f * claw.cell_volumes))


def t5(n):
    mesh = build_uniform_cartesian_mesh([0, 0], [1, 1], [n, n], periodic=True)
    claw = LinearAdvectionDiffusion(mesh, beta=lambda x, y: np.array(
        [np.sin(4 * np.pi * y), -np.cos(4 * np.pi * x)]))
    claw.set_initial_condition(lambda x, y: np.cos(4 * np.pi * y))
    return claw, solver_for(claw, type="rusanov")


def bathymetry(x):
    s = np.where((x >= 1.4) & (x <= 1.6), 1.0, 0.0)
    h = -s * 0.25 * (1.0 + np.cos(10.0 * np.pi * (x - 1.5)))
    dh = s * 2.5 * np.pi * np.sin(10.0 * np.pi * (x - 1.5))
    return h, dh


def t11(n, eps=0.2):
    mesh = build_1d_cartesian_mesh(np.linspace(0.0, 2.0, n + 1))
    claw = ShallowWater(mesh, grav=9.812)
    x = mesh.cell_centers[0]
    h, dh = bathymetry(x)
    claw.set_state(np.where((x >= 1.1) & (x <= 1.2), 1.0 + eps, 1.0), h, 0.0, grad_h=dh[None])
    return claw, solver_for(claw, type="hll", bc={k: ("wall", None) for k in (1, 2)})


def t12(n):
    mesh = build_uniform_cartesian_mesh([0, 0], [50, 50], [n, n])
    claw = ShallowWater(mesh, grav=9.8)
    claw.set_state(lambda x, y: np.where((x - 25) ** 2 + (y - 25) ** 2 <= 121.0, 10.0, 1.0),
                   0.0, [0.0, 0.0])
    return claw, solver_for(claw, type="hll", bc={k: ("wall", None) for k in (1, 2, 3, 4)})


def t15(n):
    mesh = build_1d_cartesian_mesh(np.linspace(-5.0, 5.0, n + 1))
    claw = Euler(mesh, gamma=GAMMA)
    x = mesh.cell_centers[0]
    left = x < -4.0
    rl, vl, pl = 27.0 / 7.0, 4.0 * np.sqrt(35.0) / 9.0, 31.0 / 3.0
    claw.set_state(np.where(left, rl, 1.0 + 0.2 * np.sin(5.0 * x)),
                   np.where(left, vl, 0.0)[None], np.where(left, pl, 1.0))
    return claw, solver_for(claw, type="hll",
                               bc={1: ("supin", (rl, [vl], pl)), 2: ("slipwall", None)})


def t17(n):
    mesh = build_uniform_cartesian_mesh([0, 0], [1, 1], [n, n])
    claw = Euler(mesh, gamma=GAMMA)
    x, y = mesh.cell_centers
    q = [(x >= .5) & (y >= .5), (x < .5) & (y >= .5), (x < .5) & (y < .5), (x >= .5) & (y < .5)]
    claw.set_state(np.where(q[0] | q[2], 1.1, 0.5065),
                   np.array([np.select(q, [0.0, 0.8939, 0.8939, 0.0]),
                             np.select(q, [0.0, 0.0, 0.8939, 0.8939])]),
                   np.where(q[0] | q[2], 1.1, 0.35))
    return claw, solver_for(claw, type="hll", bc={k: ("supout", None) for k in (1, 2, 3, 4)})


def t18(n):
    """n = cells per unit length; squares on [0, 3] x [0, 1] minus the step."""
    box = build_cartesian_mesh([np.linspace(0.0, 3.0, 3 * n + 1), np.linspace(0.0, 1.0, n + 1)])
    xc = box.cell_centers
    keep = ~((xc[0] > 0.6) & (xc[1] < 0.2))

    def label(face):
        if np.all(np.abs(face[0]) < 1e-9):
            return 1
        if np.all(np.abs(face[0] - 3.0) < 1e-9):
            return 2
        return 3

    mesh = build_unstructured_mesh("hcube", box.node_coords, box.cell_nodes[:, keep], label)
    claw = Euler(mesh, gamma=GAMMA)
    claw.set_state(1.4, [3.0, 0.0], 1.0)
    return claw, solver_for(claw, type="hll", bc={1: ("supin", (1.4, [3.0, 0.0], 1.0)),
                                                     2: ("supout", None), 3: ("slipwall", None)})


def t19(n):
    mesh = build_uniform_cartesian_mesh([0, 0], [0.3, 0.3], [n, n])
    claw = Euler(mesh, gamma=GAMMA)
    x, y = mesh.cell_centers
    inside = x + y <= 0.15
    claw.set_state(np.where(inside, 0.125, 1.0), [0.0, 0.0], np.where(inside, 0.14, 1.0))
    return claw, solver_for(claw, type="hll", bc={k: ("slipwall", None) for k in (1, 2, 3, 4)})


def _kinetic_swe(c):
    return _integral(c, 0.5 * np.sum(c.Q[1:] ** 2, axis=0) / c.Q[0] / c.grav)


def _kinetic_gas(c):
    return _integral(c, 0.5 * np.sum(c.Q[1:-1] ** 2, axis=0) / c.Q[0])


def _rho2(c):
    return _integral(c, c.Q[0] ** 2)


# name -> build, levels, snapshot times, integrated output (LaTeX label, function)
TS2 = {
    "T5": (t5, [50, 100, 200, 400], [1.0], (r"$\int_\Omega q^2\,dx$", _rho2)),
    "T11": (t11, [200, 400, 800, 1600, 3200], [0.2],
            (r"$\int_\Omega (\eta-1)^2\,dx$",
             lambda c: _integral(c, (c.Q[0] / c.grav - c.h - 1.0) ** 2))),
    "T12": (t12, [50, 100, 200, 400], [0.5, 1.0, 1.5, 2.0],
            (r"$\int_\Omega \rho|v|^2/(2g)\,dx$", _kinetic_swe)),
    "T15": (t15, [250, 500, 1000, 2000, 4000, 8000, 16000], [1.8], (r"$\int_\Omega \rho^2\,dx$", _rho2)),
    "T17": (t17, [50, 100, 200, 400], [0.0625, 0.125, 0.1875, 0.25],
            (r"$\int_\Omega \rho^2\,dx$", _rho2)),
    "T18": (t18, [20, 40, 80, 160], [1.5, 3.0], (r"$\int_\Omega \rho^2\,dx$", _rho2)),
    "T19": (t19, [50, 100, 200, 400], [0.25, 0.5, 0.75, 1.0],
            (r"$\int_\Omega \rho|v|^2/2\,dx$", _kinetic_gas)),
}


# ====================================================================
# T13: quasi-1D nozzle
# ====================================================================
MUS = [0.5, 1.0, 1.5]
NOZZLE_LEVELS = [50, 100, 200, 400]


def area(mu, x):
    return 3.0 + 4.0 * (mu - 3.0) * (x / 10.0) * (1.0 - x / 10.0)


def nozzle_edges(n, stretched):
    if not stretched:
        return np.linspace(0.0, 10.0, n + 1)
    s = (np.arange(n) + 0.5) / n
    w = 1.0 - 0.95 * np.exp(-((s - 0.5) / 0.15) ** 2)        # cells 20 times smaller at mid-nozzle
    e = np.concatenate([[0.0], np.cumsum(w)])
    return 10.0 * e / e[-1]


def t13(n, mu, stretched=False):
    mesh = build_1d_cartesian_mesh(nozzle_edges(n, stretched))
    claw = QuasiOneDEuler(mesh, area=lambda x: area(mu, x),
                          dAdx=lambda x: 0.4 * (mu - 3.0) * (1.0 - 2.0 * x / 10.0), gamma=GAMMA)
    claw.set_initial_condition(claw.A * claw.to_conservative(np.ones(n), np.zeros((1, n)), np.ones(n)))
    return claw, solver_for(claw, type="hll", bc={1: ("subin", (1.0, [0.0], 1.0)),
                                                     2: ("subout", (1.0, [0.0], 0.7))})
