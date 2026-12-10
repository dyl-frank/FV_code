"""ETOPO bathymetry / topography (NOAA ERDDAP dataset "etopo180", 1 arc-minute)."""
import io
import urllib.request

import numpy as np

from . import paths


def load_etopo_overview(lon_min, lon_max, lat_min, lat_max, step=4):
    """Coarse ETOPO grid (every `step` arc-minutes, downloaded at that spacing) for maps of an
    area larger than the model domain. Cached as data/bathymetry/etopo_overview_<region>_<step>min.npz."""
    cache = paths.BATHYMETRY / f"etopo_overview_{lon_min}_{lon_max}_{lat_min}_{lat_max}_{step}min.npz"
    if not cache.exists():
        print("overview bathymetry missing, downloading from NOAA ERDDAP (one time) ...")
        url = ("https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.csv?"
               f"altitude%5B({lat_min}):{step}:({lat_max})%5D%5B({lon_min}):{step}:({lon_max})%5D")
        _download(url, cache)
    d = np.load(cache)
    return d["lon"], d["lat"], d["z"]


def _download(url, cache):
    with urllib.request.urlopen(url, timeout=300) as resp:
        raw = resp.read().decode()
    data = np.genfromtxt(io.StringIO(raw), delimiter=",", skip_header=2)
    lat_all, lon_all, z_all = data[:, 0], data[:, 1], data[:, 2]
    lat, lon = np.unique(lat_all), np.unique(lon_all)
    z = np.empty((lat.size, lon.size))
    z[np.searchsorted(lat, lat_all), np.searchsorted(lon, lon_all)] = z_all
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, lon=lon, lat=lat, z=z)


def load_etopo(lon_min, lon_max, lat_min, lat_max, stride):
    """ETOPO elevation [m, + above sea level] on a regular lon/lat grid, every `stride`
    arc-minutes. The 1-arc-minute grid for the region is downloaded from NOAA ERDDAP only if
    data/bathymetry/etopo_<region>_1min.npz is missing (that file is committed to git, so
    normally never); coarser grids are subsampled from it offline."""
    cache = paths.BATHYMETRY / f"etopo_{lon_min}_{lon_max}_{lat_min}_{lat_max}_1min.npz"
    if not cache.exists():
        url = ("https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.csv?"
               f"altitude%5B({lat_min}):1:({lat_max})%5D%5B({lon_min}):1:({lon_max})%5D")
        print("bathymetry cache missing, downloading from NOAA ERDDAP (one time) ...")
        _download(url, cache)
    d = np.load(cache)
    return d["lon"][::stride], d["lat"][::stride], d["z"][::stride, ::stride]
