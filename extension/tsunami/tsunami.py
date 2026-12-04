"""2011 Tohoku-Oki tsunami on real bathymetry.

* Bathymetry : NOAA ETOPO 2022-class global relief (ERDDAP dataset "etopo180", 1 arc-minute),
               downloaded once and cached in ./data/.
* Tsunami    : initial sea-surface displacement from an Okada (1985) elastic dislocation of a
               single rectangular fault patch with Tohoku-Oki parameters (Mw ~ 9.0), the
               standard way tsunami models are initialised (same idea as GeoClaw's dtopotools).
* Model      : shallow water equations on a local equirectangular projection (meters), no
               Coriolis, open boundaries. Dry land is NOT treated: cells with elevation above
               sea level are given a thin water layer (H_MIN) so the solver stays stable. The
               shoreline therefore acts as a (partially) reflecting slope; there is no run-up.

Usage:  python tsunami.py [--hours 3] [--res 3] [--plot]
        --res  : grid spacing in arc-minutes (3 -> ~5 km)
"""
import argparse
import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from CLAW import ShallowWater
from mesh import build_cartesian_mesh
from fast_solver import FastRiemannSolver, FastTimeStepper
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tsunami_paraview import export_paraview
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tohoku_uq"))
from okada import okada_uz

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- domain
LON_MIN, LON_MAX = 138.0, 153.0
LAT_MIN, LAT_MAX = 33.0, 43.0
R_EARTH = 6371.0e3
H_MIN = 20.0            # minimum water depth [m] (also used on land)
GRAV = 9.81

# ---------------------------------------------------------------- source (single-patch Tohoku-Oki)
FAULT = dict(
    lon=143.0, lat=38.0,      # fault-plane centroid (surface projection)
    depth=25.0e3,             # centroid depth [m] (top edge ~6 km)
    strike=193.0,             # deg clockwise from north
    dip=12.0,                 # deg
    rake=90.0,                # pure thrust
    length=400.0e3,           # along strike [m]
    width=180.0e3,            # down dip [m]
    slip=20.0,                       # [m]
)

# DART-style gauge locations to record (lon, lat) -- DART 21418 and an offshore Sendai point
GAUGES = {"DART21418": (148.6983, 38.7178), "offshore_Sendai": (142.5, 38.2), "Fukushima_NPP": (141.038889, 37.421389)}


# ================================================================ bathymetry
def load_etopo(lon_min, lon_max, lat_min, lat_max, stride):
    """ETOPO elevation [m, + above sea level] on a regular lon/lat grid, every `stride`
    arc-minutes. The 1-arc-minute grid for the region is downloaded from NOAA ERDDAP only if
    data/etopo_<region>_1min.npz is missing (that file is committed to git, so normally never);
    coarser grids are subsampled from it offline."""
    cache = HERE / "data" / f"etopo_{lon_min}_{lon_max}_{lat_min}_{lat_max}_1min.npz"
    if not cache.exists():
        url = ("https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.csv?"
               f"altitude%5B({lat_min}):1:({lat_max})%5D%5B({lon_min}):1:({lon_max})%5D")
        print("bathymetry cache missing, downloading from NOAA ERDDAP (one time) ...")
        with urllib.request.urlopen(url, timeout=300) as resp:
            raw = resp.read().decode()
        data = np.genfromtxt(io.StringIO(raw), delimiter=",", skip_header=2)
        lat_all, lon_all, z_all = data[:, 0], data[:, 1], data[:, 2]
        lat, lon = np.unique(lat_all), np.unique(lon_all)
        z = np.empty((lat.size, lon.size))
        z[np.searchsorted(lat, lat_all), np.searchsorted(lon, lon_all)] = z_all
        cache.parent.mkdir(exist_ok=True)
        np.savez_compressed(cache, lon=lon, lat=lat, z=z)
    d = np.load(cache)
    return d["lon"][::stride], d["lat"][::stride], d["z"][::stride, ::stride]


# ================================================================ USGS finite-fault model
USGS_FSP_URL = ("https://earthquake.usgs.gov/product/finite-fault/usp000hvnu/us/"
                "1539808472261/complete_inversion.fsp")
USGS_FSP = HERE / "data" / "usgs_tohoku_complete_inversion.fsp"


def load_usgs_fsp(path=USGS_FSP):
    """Parse the USGS/NEIC finite-fault (.fsp) model of the 2011 Tohoku-Oki earthquake
    (Hayes 2011/2014, Mw 9.0, 3 segments, 325 subfaults, peak slip ~55 m).
    Downloaded once into data/ (small text file) if missing. Returns a dict of arrays, one
    entry per subfault: lon, lat, depth [m, subfault center], slip [m], rake, strike, dip [deg],
    length (along strike) and width (down dip) [m]."""
    import re
    if not Path(path).exists():
        print("USGS finite-fault model missing, downloading (one time) ...")
        Path(path).parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(USGS_FSP_URL, path)
    text = Path(path).read_text().splitlines()
    head = " ".join(text[:30])
    dx = float(re.search(r"Dx\s*=\s*([\d.]+)\s*km", head).group(1)) * 1e3
    dz = float(re.search(r"Dz\s*=\s*([\d.]+)\s*km", head).group(1)) * 1e3
    cols = {k: [] for k in ("lon", "lat", "depth", "slip", "rake", "strike", "dip")}
    strike = dip = None
    for line in text:
        if line.startswith("%"):
            m = re.search(r"SEGMENT # \d+: STRIKE = ([\d.]+) deg DIP = ([\d.]+) deg", line)
            if m:
                strike, dip = float(m.group(1)), float(m.group(2))
            continue
        v = line.split()
        if len(v) < 9:
            continue
        lat, lon, _, _, z, slip, rake = (float(a) for a in v[:7])
        for k, val in zip(cols, (lon, lat, z * 1e3, slip, rake, strike, dip)):
            cols[k].append(val)
    out = {k: np.array(v) for k, v in cols.items()}
    out["length"], out["width"] = dx, dz
    return out


def usgs_displacement(X, Y, lon0, lat0, kx, ky, slip_scale=1.0, model=None):
    """Vertical seabed displacement [m] at (X, Y) [m from (lon0, lat0)]: sum of Okada solutions
    of every USGS subfault, each with its own slip, rake, strike and dip (instantaneous rupture)."""
    m = model or load_usgs_fsp()
    uz = np.zeros_like(X, dtype=float)
    for i in range(m["slip"].size):
        if m["slip"][i] == 0.0:
            continue
        uz += okada_uz(X - (m["lon"][i] - lon0) * kx, Y - (m["lat"][i] - lat0) * ky,
                       m["depth"][i], m["strike"][i], m["dip"][i], m["rake"][i],
                       m["length"], m["width"], m["slip"][i] * slip_scale)
    return uz


# ================================================================ well-balanced solver
class RestBalancedSolver(FastRiemannSolver):
    """Rusanov flux + bed source are not well balanced: a lake at rest over varying bathymetry
    spontaneously generates waves. We subtract the right-hand side of the rest state
    (eta = 0, v = 0), computed once, so the rest state is exactly steady and only the
    perturbation (the tsunami) evolves. The nonlinear dynamics of the perturbation are kept."""

    def set_rest_state(self, Q_rest):
        self.rhs_rest = FastRiemannSolver.solve_F(self, Q_rest).copy()

    def solve_F(self, Q):
        return super().solve_F(Q) - self.rhs_rest


# ================================================================ gauge recording
class GaugeStepper(FastTimeStepper):
    """FastTimeStepper that samples eta (and speed) at the gauges after EVERY time step,
    independent of the snapshot frequency. Bilinear interpolation between the 4 surrounding
    cell centers (nearest cell if any of them is land)."""

    def setup_gauges(self, gauges, xc, yc, lon0, lat0, kx, ky, h, ocean):
        ny, nx = h.shape
        self.g_names, self.g_idx, self.g_w = [], [], []
        for name, (lon, lat) in gauges.items():
            gx, gy = (lon - lon0) * kx, (lat - lat0) * ky
            if not (xc[0] <= gx <= xc[-1] and yc[0] <= gy <= yc[-1]):
                print(f"  gauge {name}: outside the domain, skipped")
                continue
            i = int(np.clip(np.searchsorted(xc, gx) - 1, 0, nx - 2))
            j = int(np.clip(np.searchsorted(yc, gy) - 1, 0, ny - 2))
            fx, fy = (gx - xc[i]) / (xc[i + 1] - xc[i]), (gy - yc[j]) / (yc[j + 1] - yc[j])
            idx = np.array([j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1])
            w = np.array([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
            if not ocean.ravel()[idx].all():                 # land nearby -> nearest cell only
                w = np.eye(4)[np.argmax(w)]
            depth = float(h.ravel()[idx] @ w)
            print(f"  gauge {name}: depth {depth:.0f} m" + ("  (WARNING: on/near land)" if depth <= 2 * H_MIN else ""))
            self.g_names.append(name); self.g_idx.append(idx); self.g_w.append(w)
        self.h_flat = h.ravel()
        self.g_t, self.g_eta, self.g_speed, self._t = [], [], [], 0.0
        self._sample()

    def _sample(self):
        Q = self.claw.Q
        eta = Q[0] / GRAV - self.h_flat
        speed = np.hypot(Q[1], Q[2]) / np.maximum(Q[0], 1e-12)
        self.g_t.append(self._t)
        self.g_eta.append([eta[i] @ w for i, w in zip(self.g_idx, self.g_w)])
        self.g_speed.append([speed[i] @ w for i, w in zip(self.g_idx, self.g_w)])

    def advance_time_step(self, dt):
        super().advance_time_step(dt)
        self._t += dt
        self._sample()

    def save_gauges(self, path):
        np.savez(path, t=np.array(self.g_t), names=np.array(self.g_names),
                 eta=np.array(self.g_eta).T, speed=np.array(self.g_speed).T,
                 lon=np.array([GAUGES[n][0] for n in self.g_names]),
                 lat=np.array([GAUGES[n][1] for n in self.g_names]))
        print(f"gauge time series ({len(self.g_t)} samples) -> {path}")


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--res", type=int, default=3, help="grid spacing in arc-minutes (multiple of 1)")
    ap.add_argument("--output-every", type=int, default=20)
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--source", choices=["usgs", "simple"], default="usgs",
                    help="usgs: 325-subfault USGS finite-fault model; simple: single patch (FAULT dict)")
    ap.add_argument("--slip-scale", type=float, default=1.0, help="multiply all slip (sensitivity)")
    ap.add_argument("--no-export", action="store_true", help="skip the ParaView export")
    ap.add_argument("--plot", action="store_true", help="plot bathymetry + initial displacement and exit")
    ap.add_argument("--export-only", action="store_true", help="only re-export existing output to ParaView")
    args = ap.parse_args()
    if args.export_only:
        export_paraview(HERE / "output_tsunami")
        return

    lon_g, lat_g, z_g = load_etopo(LON_MIN, LON_MAX, LAT_MIN, LAT_MAX, args.res)
    z_interp = RegularGridInterpolator((lat_g, lon_g), z_g, bounds_error=False, fill_value=None)

    # local projection about the domain center
    lon0, lat0 = 0.5 * (LON_MIN + LON_MAX), 0.5 * (LAT_MIN + LAT_MAX)
    kx = R_EARTH * np.cos(np.radians(lat0)) * np.pi / 180.0     # m per deg lon
    ky = R_EARTH * np.pi / 180.0                                 # m per deg lat

    # grid cell edges in meters: one cell per ETOPO sample spacing
    x_edges = (np.linspace(lon_g[0], lon_g[-1], lon_g.size) - lon0) * kx
    y_edges = (np.linspace(lat_g[0], lat_g[-1], lat_g.size) - lat0) * ky
    mesh = build_cartesian_mesh([x_edges, y_edges])
    nx, ny = x_edges.size - 1, y_edges.size - 1
    print(f"mesh: {nx} x {ny} cells, dx = {np.diff(x_edges).mean()/1e3:.2f} km, "
          f"dy = {np.diff(y_edges).mean()/1e3:.2f} km")

    # cell-center fields (first direction fastest -> arrays of shape (ny, nx) raveled in C order)
    xc = 0.5 * (x_edges[1:] + x_edges[:-1])
    yc = 0.5 * (y_edges[1:] + y_edges[:-1])
    XC, YC = np.meshgrid(xc, yc)
    LON, LAT = XC / kx + lon0, YC / ky + lat0
    elev = z_interp(np.column_stack([LAT.ravel(), LON.ravel()])).reshape(ny, nx)

    ocean = elev < -H_MIN
    h = np.where(ocean, -elev, H_MIN)                            # bed depth below sea level
    grad_h = np.stack([np.gradient(h, xc, axis=1).ravel(),
                       np.gradient(h, yc, axis=0).ravel()])

    # initial sea surface = seabed displacement (instantaneous rupture, ocean cells only)
    if args.source == "usgs":
        uz = usgs_displacement(XC, YC, lon0, lat0, kx, ky, args.slip_scale)
    else:
        fx = (FAULT["lon"] - lon0) * kx
        fy = (FAULT["lat"] - lat0) * ky
        uz = okada_uz(XC - fx, YC - fy, FAULT["depth"], FAULT["strike"], FAULT["dip"],
                      FAULT["rake"], FAULT["length"], FAULT["width"], FAULT["slip"] * args.slip_scale)
    eta0 = np.where(ocean, uz, 0.0)
    print(f"initial displacement: max uplift {uz.max():.2f} m, max subsidence {uz.min():.2f} m")

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        im = ax[0].pcolormesh(LON, LAT, elev, cmap="terrain", vmin=-8000, vmax=3000, shading="auto")
        fig.colorbar(im, ax=ax[0], label="elevation [m]")
        ax[0].set_title("ETOPO bathymetry / topography")
        v = np.abs(eta0).max()
        im = ax[1].pcolormesh(LON, LAT, eta0, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto")
        fig.colorbar(im, ax=ax[1], label="eta0 [m]")
        ax[1].contour(LON, LAT, elev, [0], colors="k", linewidths=0.6)
        ax[1].set_title("Okada initial sea-surface displacement")
        for a in ax:
            a.set_xlabel("lon"); a.set_ylabel("lat"); a.set_aspect(1 / np.cos(np.radians(lat0)))
        fig.tight_layout()
        path = HERE / "figures" / "tsunami_setup.png"
        path.parent.mkdir(exist_ok=True)
        fig.savefig(path, dpi=130)
        print("wrote", path)
        return

    out_dir = HERE / "output_tsunami"
    out_dir.mkdir(exist_ok=True)
    np.savez(out_dir / "geometry.npz", XC=XC, YC=YC, LON=LON, LAT=LAT, elev=elev, ocean=ocean)

    claw = ShallowWater(mesh, grav=GRAV)
    claw.set_state(eta0.ravel(), h.ravel(), 0.0, grad_h=grad_h)

    solver = RestBalancedSolver(claw, bc={k: ("wall", None) for k in (1, 2, 3, 4)})
    Q_rest = np.vstack([GRAV * h.ravel()[None], np.zeros((2, h.size))])
    solver.set_rest_state(Q_rest)
    stepper = GaugeStepper(claw, solver, type="rk4", cfl=args.cfl)
    print("gauges:")
    stepper.setup_gauges(GAUGES, xc, yc, lon0, lat0, kx, ky, h, ocean)
    stepper.run(T_end=args.hours * 3600.0,
                output_dir=out_dir,
                output_every=args.output_every)
    stepper.save_gauges(out_dir / "gauges.npz")
    if not args.no_export:
        export_paraview(out_dir)


if __name__ == "__main__":
    main()
