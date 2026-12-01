"""Monte Carlo source priors for a single-patch Tohoku-Oki fault, for use with okada_uz.

Two modes
  'tohoku' : uncertainty about a 2011-type rupture (magnitude spread from published inversions)
  'future' : interface rupture of a magnitude YOU supply (Thingbaijam et al. 2017 scaling)

Each prior is tagged [DATA] (fitted or bounded by published values) or [CHOICE]
(a modelling judgement: change it and test the sensitivity). See README.md.

All lengths are in metres, angles in degrees, potency (L*W*slip) in m^3.
"""
import numpy as np

M_PER_DEG = 111.2e3

# Your baseline fault (centroid), used only to anchor the position of the up-dip edge.
BASE = dict(lon=143.0, lat=38.0, depth=25.0e3, strike=193.0, dip=12.0,
            rake=90.0, length=400.0e3, width=180.0e3, slip=20.0)


def _shift(lon, lat, azimuth_deg, dist_m):
    """Move a point by dist_m along an azimuth (deg clockwise from north), flat-earth."""
    az = np.radians(azimuth_deg)
    lat2 = lat + dist_m * np.cos(az) / M_PER_DEG
    lon2 = lon + dist_m * np.sin(az) / (M_PER_DEG * np.cos(np.radians(lat)))
    return lon2, lat2


# Surface projection of the middle of the baseline fault's up-dip edge (near the Japan Trench).
TOP_LON, TOP_LAT = _shift(BASE["lon"], BASE["lat"], BASE["strike"] - 90.0,
                          0.5 * BASE["width"] * np.cos(np.radians(BASE["dip"])))

TOHOKU = dict(
    log10_potency=(12.000, 0.074),  # [DATA] mean, sd over 11 inversions (Goda et al. 2014)
    length=(340e3, 500e3),          # [CHOICE] uniform; informed by published extents
    width=(100e3, 220e3),           # [CHOICE] uniform; GSI uniform-slip 90-130, inversion grids 200-260
    strike=(192.0, 203.0),          # [DATA] range of published solutions, used as uniform
    dip=(9.0, 14.0),                # [CHOICE] uniform, covering most published single-plane dips
    rake=(81.0, 92.5),              # [DATA] range of published single values, used as uniform
    top_depth=(0.0, 10e3),          # [CHOICE] depth of up-dip edge
    sd_cross=15e3,                  # [CHOICE] sd of up-dip edge position across strike
    sd_along=30e3,                  # [CHOICE] sd of position along strike
)

# Thingbaijam, Mai & Goda (2017), subduction interface; L and W in km: (a, b, sigma)
TMG_L = (-2.412, 0.583, 0.107)
TMG_W = (-0.880, 0.366, 0.099)
TMG_MW_RANGE = (6.68, 9.19)


def _truncated_pair(rng, n, rho, k=2.0):
    """Correlated standard normals, each truncated to +/-k by rejection."""
    out = np.empty((0, 2))
    cov = [[1.0, rho], [rho, 1.0]]
    while len(out) < n:
        z = rng.multivariate_normal([0.0, 0.0], cov, size=2 * n)
        out = np.vstack([out, z[(np.abs(z) <= k).all(axis=1)]])
    return out[:n]


def sample(n, mode="tohoku", mw=None, seed=0, mu=None, rho_LW=0.139):
    """Draw n sources. Returns a dict of length-n arrays.

    mw     : 'future' mode only; scalar or length-n array (from your frequency model).
    mu     : rigidity [Pa] linking slip to Mw. Default 40 GPa ('tohoku', affects only the
             reported Mw) or 33 GPa ('future', affects slip directly).
    rho_LW : L-W residual correlation, 'future' mode (Goda et al. 2016, borrowed).
    """
    rng = np.random.default_rng(seed)
    p = TOHOKU
    u = lambda key: rng.uniform(*p[key], size=n)
    strike, dip, rake, top = u("strike"), u("dip"), u("rake"), u("top_depth")

    if mode == "tohoku":
        mu = 40e9 if mu is None else mu
        L, W = u("length"), u("width")
        potency = 10 ** rng.normal(*p["log10_potency"], size=n)
        slip = potency / (L * W)
        Mw = (np.log10(mu * potency) - 9.05) / 1.5
        along = rng.normal(0.0, p["sd_along"], n)
        downdip = np.zeros(n)
    elif mode == "future":
        if mw is None:
            raise ValueError("'future' mode needs mw")
        mu = 33e9 if mu is None else mu
        Mw = np.broadcast_to(np.asarray(mw, float), (n,)).copy()
        if Mw.min() < TMG_MW_RANGE[0] or Mw.max() > TMG_MW_RANGE[1]:
            raise ValueError(f"Mw outside scaling-law data range {TMG_MW_RANGE}")
        z = _truncated_pair(rng, n, rho_LW)
        L = 1e3 * 10 ** (TMG_L[0] + TMG_L[1] * Mw + TMG_L[2] * z[:, 0])
        W = 1e3 * 10 ** (TMG_W[0] + TMG_W[1] * Mw + TMG_W[2] * z[:, 1])
        L, W = np.minimum(L, 1420e3), np.minimum(W, 260e3)   # data limits
        potency = 10 ** (1.5 * Mw + 9.05) / mu
        slip = potency / (L * W)
        # [CHOICE] smaller ruptures float inside a 500 km x 220 km source zone
        half = np.maximum(500e3 - L, 0.0) / 2
        along = rng.uniform(-1, 1, n) * half + rng.normal(0.0, p["sd_along"], n)
        downdip = rng.uniform(0, 1, n) * np.maximum(220e3 - W, 0.0)
    else:
        raise ValueError("mode must be 'tohoku' or 'future'")

    cross = rng.normal(0.0, p["sd_cross"], n)       # + is toward the dip side
    sd, cd = np.sin(np.radians(dip)), np.cos(np.radians(dip))
    lon, lat = _shift(TOP_LON, TOP_LAT, strike, along)
    lon, lat = _shift(lon, lat, strike + 90.0, cross + (downdip + 0.5 * W) * cd)
    depth = top + (downdip + 0.5 * W) * sd          # centroid depth; top edge never above seabed

    return dict(lon=lon, lat=lat, depth=depth, strike=strike, dip=dip, rake=rake,
                length=L, width=W, slip=slip, potency=potency, Mw=Mw)


def okada_kwargs(s, i):
    """Keyword arguments for okada_uz(x, y, **kwargs) for sample i."""
    return dict(depth=s["depth"][i], strike=s["strike"][i], dip=s["dip"][i], rake=s["rake"][i],
                L=s["length"][i], W=s["width"][i], slip=s["slip"][i])


def local_xy(lon_grid, lat_grid, lon0, lat0):
    """East/north offsets [m] of grid points from a fault centroid."""
    x = (lon_grid - lon0) * M_PER_DEG * np.cos(np.radians(lat0))
    y = (lat_grid - lat0) * M_PER_DEG
    return x, y


if __name__ == "__main__":
    for mode, kw in (("tohoku", {}), ("future", {"mw": 8.5})):
        s = sample(100_000, mode=mode, **kw)
        print(f"\n{mode} {kw}   percentiles 2.5 / 50 / 97.5")
        for k, v in s.items():
            sc = 1e-3 if k in ("depth", "length", "width") else 1.0
            print(f"  {k:8s}", " ".join(f"{q:11.4g}" for q in np.percentile(v * sc, [2.5, 50, 97.5])))
