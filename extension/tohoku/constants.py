"""Model domain, physical constants and event data shared by every script."""
from datetime import datetime, timezone

# ---------------------------------------------------------------- model domain [deg]
# North edge at 46 N and east edge at 155 E: open water over most of the edge (at 43 N the edge cut
# through Hokkaido and its shelf, which made the open boundary unstable). Runs before Dec 2026 used
# (138, 153, 33, 43): see LEGACY_DOMAIN.
LON_MIN, LON_MAX = 138.0, 155.0
LAT_MIN, LAT_MAX = 33.0, 46.0
DOMAIN = (LON_MIN, LON_MAX, LAT_MIN, LAT_MAX)
LEGACY_DOMAIN = (138.0, 153.0, 33.0, 43.0)

# ---------------------------------------------------------------- physics
R_EARTH = 6371.0e3      # [m]
GRAV = 9.81             # [m/s^2]
H_MIN = 20.0            # minimum water depth [m] (also used on land: no wetting/drying)

# ---------------------------------------------------------------- event
ORIGIN_UTC = datetime(2011, 3, 11, 5, 46, 24, tzinfo=timezone.utc)   # USGS origin time
EPICENTER = (142.373, 38.297)                                         # USGS epicenter (lon, lat)
TIDE_PERIODS_H = [12.4206, 12.0, 12.6583, 23.9345, 25.8193]          # M2 S2 N2 K1 O1 [h]

# Baseline single-patch fault (centroid; Mw ~ 9.0). Used by the 'simple' deterministic source
# and to anchor the up-dip edge of the Monte Carlo priors.
BASELINE_FAULT = dict(
    lon=143.0, lat=38.0,      # fault-plane centroid (surface projection) [deg]
    depth=25.0e3,             # centroid depth [m] (top edge ~6 km)
    strike=193.0,             # deg clockwise from north
    dip=12.0,                 # deg
    rake=90.0,                # pure thrust
    length=400.0e3,           # along strike [m]
    width=180.0e3,            # down dip [m]
    slip=20.0,                # [m]
)
