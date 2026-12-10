"""Shared library of the 2011 Tohoku-Oki tsunami extension.

Modules (import them explicitly, e.g. ``from tohoku import priors``):
    paths       every file and folder location (data, outputs)
    constants   model domain, physical constants, origin time, baseline fault
    geo         lon/lat <-> local metres
    okada       Okada (1985) vertical seabed displacement
    priors      Monte Carlo priors of the single-patch source
    sources     initial displacement: USGS finite-fault model, single patch, prior sample
    bathymetry  ETOPO grid (cached in data/bathymetry/)
    model       grid + well-balanced shallow-water solver + gauge recording
    gauges      gauge locations, observed records, de-tiding
    vtk_export  ParaView export of a run

Scripts import this package after putting extension/ on sys.path; importing it puts the
finite-volume solver (../src) on sys.path. Kept free of heavy imports so pvpython can use it.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
