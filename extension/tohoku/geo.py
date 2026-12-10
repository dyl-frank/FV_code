"""Flat-earth conversions between lon/lat and local metres.

Two conventions are kept, exactly as originally written, so results are reproducible:
  * LocalProjection: the model grid, R_EARTH-based, about the domain centre;
  * shift / local_xy: the source priors and Okada offsets, M_PER_DEG = 111.2 km, about the fault centroid.
"""
import numpy as np

from .constants import R_EARTH

M_PER_DEG = 111.2e3


class LocalProjection:
    """Equirectangular projection about (lon0, lat0): x east, y north [m]."""

    def __init__(self, lon0, lat0):
        self.lon0, self.lat0 = lon0, lat0
        self.kx = R_EARTH * np.cos(np.radians(lat0)) * np.pi / 180.0     # m per deg lon
        self.ky = R_EARTH * np.pi / 180.0                                 # m per deg lat

    def to_xy(self, lon, lat):
        return (lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky

    def to_lonlat(self, x, y):
        return x / self.kx + self.lon0, y / self.ky + self.lat0


def shift(lon, lat, azimuth_deg, dist_m):
    """Move a point by dist_m along an azimuth (deg clockwise from north)."""
    az = np.radians(azimuth_deg)
    lat2 = lat + dist_m * np.cos(az) / M_PER_DEG
    lon2 = lon + dist_m * np.sin(az) / (M_PER_DEG * np.cos(np.radians(lat)))
    return lon2, lat2


def local_xy(lon_grid, lat_grid, lon0, lat0):
    """East/north offsets [m] of grid points from a fault centroid."""
    x = (lon_grid - lon0) * M_PER_DEG * np.cos(np.radians(lat0))
    y = (lat_grid - lat0) * M_PER_DEG
    return x, y
