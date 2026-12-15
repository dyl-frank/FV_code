"""Shallow-water tsunami model on ETOPO bathymetry, shared by the deterministic and Monte Carlo runs.

    dom   = Domain(res=3)                                  # grid, bathymetry, projection (built once)
    model = TsunamiModel(dom, gauges, cfl=0.4, order=1)    # solver + gauge recording (built once, Flather open boundaries)
    t, eta = model.run(eta0, hours=3.0)                    # can be called many times

Shallow water equations on a local equirectangular projection (metres), no Coriolis. Open
boundaries: Flather radiation condition to the state at rest (bc="flather", default) or plain
extrapolation (bc="out", unstable where the edge crosses steep bathymetry). Spatial order: order=1 (first order,
cell values at the faces) or order=2 (MUSCL: minmod-limited linear reconstruction of the deviation
from the lake at rest, i.e. of eta and the momentum; the rest state stays exact). Dry land is NOT treated: cells with elevation above sea level are given a thin water
layer (H_MIN) so the solver stays stable. The shoreline therefore acts as a (partially) reflecting
slope; there is no run-up.
"""
import numpy as np

from . import constants as C
from .bathymetry import load_etopo
from .geo import LocalProjection

from CLAW import ShallowWater                                   # noqa: E402  (../src, see __init__)
from fast_solver import FastRiemannSolver, FastTimeStepper      # noqa: E402
from mesh import build_cartesian_mesh                           # noqa: E402

BOUNDARY_LABELS = (1, 2, 3, 4)
BCS = ("flather", "out")
ORDERS = (1, 2)       # spatial order: 1 = piecewise constant, 2 = piecewise linear (minmod-limited MUSCL)


class Domain:
    """Cartesian grid with one cell per ETOPO sample (every `res` arc-minutes) over `bounds`.
    Cell-center arrays have shape (ny, nx) and are raveled in C order (x fastest)."""

    def __init__(self, res=3, bounds=C.DOMAIN):
        from scipy.interpolate import RegularGridInterpolator
        lon_min, lon_max, lat_min, lat_max = bounds
        lon_g, lat_g, z_g = load_etopo(lon_min, lon_max, lat_min, lat_max, res)
        z_interp = RegularGridInterpolator((lat_g, lon_g), z_g, bounds_error=False, fill_value=None)
        self.proj = p = LocalProjection(0.5 * (lon_min + lon_max), 0.5 * (lat_min + lat_max))

        x_edges = (np.linspace(lon_g[0], lon_g[-1], lon_g.size) - p.lon0) * p.kx
        y_edges = (np.linspace(lat_g[0], lat_g[-1], lat_g.size) - p.lat0) * p.ky
        self.mesh = build_cartesian_mesh([x_edges, y_edges])
        self.nx, self.ny = x_edges.size - 1, y_edges.size - 1
        self.dx_km, self.dy_km = np.diff(x_edges).mean() / 1e3, np.diff(y_edges).mean() / 1e3

        self.xc = 0.5 * (x_edges[1:] + x_edges[:-1])
        self.yc = 0.5 * (y_edges[1:] + y_edges[:-1])
        self.XC, self.YC = np.meshgrid(self.xc, self.yc)
        self.LON, self.LAT = self.XC / p.kx + p.lon0, self.YC / p.ky + p.lat0
        self.elev = z_interp(np.column_stack([self.LAT.ravel(), self.LON.ravel()])).reshape(self.ny, self.nx)

        self.ocean = self.elev < -C.H_MIN
        self.h = np.where(self.ocean, -self.elev, C.H_MIN)                 # bed depth below sea level
        self.grad_h = np.stack([np.gradient(self.h, self.xc, axis=1).ravel(),
                                np.gradient(self.h, self.yc, axis=0).ravel()])

    def describe(self):
        return f"mesh: {self.nx} x {self.ny} cells, dx = {self.dx_km:.2f} km, dy = {self.dy_km:.2f} km"

    def save_geometry(self, path):
        np.savez(path, XC=self.XC, YC=self.YC, LON=self.LON, LAT=self.LAT, elev=self.elev, ocean=self.ocean)


# ================================================================ well-balanced solver
class RestBalancedSolver(FastRiemannSolver):
    """Rusanov flux + bed source are not well balanced: a lake at rest over varying bathymetry
    spontaneously generates waves. We subtract the right-hand side of the rest state
    (eta = 0, v = 0), computed once, so the rest state is exactly steady and only the
    perturbation (the tsunami) evolves. The nonlinear dynamics of the perturbation are kept.
    The subtraction is FastRiemannSolver.rhs_offset, fused into its parallel source-term pass."""

    def set_rest_state(self, Q_rest):
        # second order: reconstruct the deviation from the rest state (eta and momentum), so the
        # limiter acts on the wave and not on the bathymetry, and the rest state stays exact
        self.recon_ref = np.ascontiguousarray(Q_rest, dtype=float)
        self.rhs_offset = None
        self.rhs_rest = FastRiemannSolver.solve_F(self, Q_rest).copy()
        self.rhs_offset = self.rhs_rest


# ================================================================ gauge recording
class GaugeStepper(FastTimeStepper):
    """FastTimeStepper that samples eta (and speed) at the gauges after EVERY time step,
    independent of the snapshot frequency. Bilinear interpolation between the 4 surrounding
    cell centers (nearest cell if any of them is land)."""

    dt_rule = "min_width"                        # the time step the tsunami runs were set up with

    def setup_gauges(self, gauges, dom, verbose=True):
        nx, ny = dom.nx, dom.ny
        xc, yc = dom.xc, dom.yc
        self.g_names, self.g_lonlat, self.g_idx, self.g_w = [], [], [], []
        for name, (lon, lat) in gauges.items():
            gx, gy = dom.proj.to_xy(lon, lat)
            if not (xc[0] <= gx <= xc[-1] and yc[0] <= gy <= yc[-1]):
                if verbose:
                    print(f"  gauge {name}: outside the domain, skipped")
                continue
            i = int(np.clip(np.searchsorted(xc, gx) - 1, 0, nx - 2))
            j = int(np.clip(np.searchsorted(yc, gy) - 1, 0, ny - 2))
            fx, fy = (gx - xc[i]) / (xc[i + 1] - xc[i]), (gy - yc[j]) / (yc[j + 1] - yc[j])
            idx = np.array([j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1])
            w = np.array([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
            if not dom.ocean.ravel()[idx].all():                 # land nearby -> nearest cell only
                w = np.eye(4)[np.argmax(w)]
            depth = float(dom.h.ravel()[idx] @ w)
            if verbose:
                print(f"  gauge {name}: depth {depth:.0f} m"
                      + ("  (WARNING: on/near land)" if depth <= 2 * C.H_MIN else ""))
            self.g_names.append(name); self.g_lonlat.append((lon, lat))
            self.g_idx.append(idx); self.g_w.append(w)
        self.h_flat = dom.h.ravel()
        # only the gauge cells are read at every step (not the whole grid)
        self._g_cells = np.concatenate(self.g_idx) if self.g_idx else np.zeros(0, dtype=int)
        self._g_h = self.h_flat[self._g_cells]
        self.reset_gauges()

    def reset_gauges(self):
        self.g_t, self.g_eta, self.g_speed, self._t = [], [], [], 0.0
        self._sample()

    def _sample(self):
        Qg = self.claw.Q[:, self._g_cells]                   # (3, 4 * ngauges)
        eta = Qg[0] / C.GRAV - self._g_h
        speed = np.hypot(Qg[1], Qg[2]) / np.maximum(Qg[0], 1e-12)
        self.g_t.append(self._t)
        self.g_eta.append([eta[4 * k:4 * k + 4] @ w for k, w in enumerate(self.g_w)])
        self.g_speed.append([speed[4 * k:4 * k + 4] @ w for k, w in enumerate(self.g_w)])

    def advance_time_step(self, dt):
        super().advance_time_step(dt)
        self._t += dt
        self._sample()

    def series(self):
        """t (nt,), eta (ngauge, nt)."""
        return np.array(self.g_t), np.array(self.g_eta).T

    def save_gauges(self, path):
        lonlat = np.array(self.g_lonlat).reshape(-1, 2)
        np.savez(path, t=np.array(self.g_t), names=np.array(self.g_names),
                 eta=np.array(self.g_eta).T, speed=np.array(self.g_speed).T,
                 lon=lonlat[:, 0], lat=lonlat[:, 1])
        print(f"gauge time series ({len(self.g_t)} samples) -> {path}")


class _NoSnapshotStepper(GaugeStepper):
    def write_to_output(self, *a, **k):              # Monte Carlo runs keep the gauges only
        pass


# ================================================================ model
class TsunamiModel:
    """Solver set up once on a Domain; `run(eta0, hours)` can then be called repeatedly."""

    def __init__(self, dom, gauges, cfl=0.4, bc="flather", snapshots=True, verbose=True, order=1):
        if bc not in BCS:
            raise ValueError(f"bc must be one of {BCS}")
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        self.order = order
        self.dom = dom
        self.claw = ShallowWater(dom.mesh, grav=C.GRAV)
        self.claw.set_state(np.zeros(dom.h.size), dom.h.ravel(), 0.0, grad_h=dom.grad_h)
        Q_rest = np.vstack([C.GRAV * dom.h.ravel()[None], np.zeros((2, dom.h.size))])
        far_field = Q_rest if bc == "flather" else None            # radiate towards the sea at rest
        self.solver = RestBalancedSolver(self.claw, bc={k: (bc, far_field) for k in BOUNDARY_LABELS}, p=order)
        self.solver.set_rest_state(Q_rest)
        stepper_cls = GaugeStepper if snapshots else _NoSnapshotStepper
        self.stepper = stepper_cls(self.claw, self.solver, type="rk4", cfl=cfl)
        if verbose:
            print("gauges:")
        self.stepper.setup_gauges(gauges, dom, verbose)
        self.names = list(self.stepper.g_names)

    def run(self, eta0, hours, output_dir="unused", output_every=0):
        """Start from sea surface eta0 (ny, nx) at rest; returns the gauge series t, eta (ngauge, nt)."""
        self.claw.set_state(np.asarray(eta0).ravel(), self.dom.h.ravel(), 0.0, grad_h=self.dom.grad_h)
        self.stepper.reset_gauges()
        self.stepper.run(T_end=hours * 3600.0, output_dir=output_dir, output_every=output_every)
        return self.stepper.series()
