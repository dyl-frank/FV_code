"""2011 Tohoku-Oki tsunami on real bathymetry: one deterministic run.

* Bathymetry : NOAA ETOPO global relief, 1 arc-minute, cached in data/bathymetry/ (tohoku.bathymetry).
* Tsunami    : initial sea surface = Okada (1985) seabed displacement of either the 325-subfault
               USGS finite-fault model (default) or the single baseline patch (tohoku.sources).
* Model      : shallow water equations, well-balanced, no run-up (tohoku.model).

Usage:  python tsunami.py [--hours 3] [--res 3] [--source usgs|simple] [--bc flather|out] [--order 1|2] [--plot]
        --res  : grid spacing in arc-minutes (3 -> ~5 km)
Output: output_tsunami/ (solution.npz, geometry.npz, gauges.npz, paraview/)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tohoku import paths, sources                                      # noqa: E402
from tohoku.constants import BASELINE_FAULT                             # noqa: E402
from tohoku.gauges import DETERMINISTIC_GAUGES                          # noqa: E402
from tohoku.model import Domain, TsunamiModel                           # noqa: E402
from tohoku.vtk_export import export_paraview                           # noqa: E402


def plot_setup(dom, eta0, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    im = ax[0].pcolormesh(dom.LON, dom.LAT, dom.elev, cmap="terrain", vmin=-8000, vmax=3000, shading="auto")
    fig.colorbar(im, ax=ax[0], label="elevation [m]")
    ax[0].set_title("ETOPO bathymetry / topography")
    v = np.abs(eta0).max()
    im = ax[1].pcolormesh(dom.LON, dom.LAT, eta0, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto")
    fig.colorbar(im, ax=ax[1], label="eta0 [m]")
    ax[1].contour(dom.LON, dom.LAT, dom.elev, [0], colors="k", linewidths=0.6)
    ax[1].set_title("Okada initial sea-surface displacement")
    for a in ax:
        a.set_xlabel("lon"); a.set_ylabel("lat"); a.set_aspect(1 / np.cos(np.radians(dom.proj.lat0)))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--res", type=int, default=3, help="grid spacing in arc-minutes (multiple of 1)")
    ap.add_argument("--output-every", type=int, default=20)
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--order", type=int, choices=[1, 2], default=1,
                    help="spatial order: 1 = first order, 2 = MUSCL (minmod) reconstruction")
    ap.add_argument("--source", choices=["usgs", "simple"], default="usgs",
                    help="usgs: 325-subfault USGS finite-fault model; simple: single baseline patch")
    ap.add_argument("--bc", choices=["flather", "out"], default="flather",
                    help="open boundary: Flather radiation condition (default) or plain extrapolation")
    ap.add_argument("--slip-scale", type=float, default=1.0, help="multiply all slip (sensitivity)")
    ap.add_argument("--no-export", action="store_true", help="skip the ParaView export")
    ap.add_argument("--plot", action="store_true", help="plot bathymetry + initial displacement and exit")
    ap.add_argument("--export-only", action="store_true", help="only re-export existing output to ParaView")
    ap.add_argument("--out", default=str(paths.TSUNAMI_OUT))
    args = ap.parse_args()
    out_dir = Path(args.out)
    if args.export_only:
        export_paraview(out_dir)
        return

    dom = Domain(args.res)
    print(dom.describe())

    # initial sea surface = seabed displacement (instantaneous rupture, ocean cells only)
    if args.source == "usgs":
        uz = sources.usgs_displacement(dom.XC, dom.YC, dom.proj, args.slip_scale)
    else:
        uz = sources.patch_displacement(dom.XC, dom.YC, dom.proj, BASELINE_FAULT, args.slip_scale)
    eta0 = np.where(dom.ocean, uz, 0.0)
    print(f"initial displacement: max uplift {uz.max():.2f} m, max subsidence {uz.min():.2f} m")

    if args.plot:
        plot_setup(dom, eta0, paths.TSUNAMI_FIGURES / "tsunami_setup.png")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    dom.save_geometry(out_dir / "geometry.npz")
    model = TsunamiModel(dom, DETERMINISTIC_GAUGES, cfl=args.cfl, bc=args.bc, order=args.order)
    model.run(eta0, args.hours, output_dir=out_dir, output_every=args.output_every)
    model.stepper.save_gauges(out_dir / "gauges.npz")
    if not args.no_export:
        export_paraview(out_dir)


if __name__ == "__main__":
    main()
