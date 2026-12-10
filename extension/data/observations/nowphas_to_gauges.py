"""Convert the NOWPHAS 2011 Tohoku GPS-buoy raw data to de-tided eta records for the gauge registry.

Source: https://nowphas.mlit.go.jp/pastdata/?lng=eng  ->  2011TohokuTsunamiDataPack_en.zip
(1 Hz GPS positions of the buoys 801-807; the record of sites 801-807 breaks during the tsunami).

    python nowphas_to_gauges.py PATH/TO/2011TohokuTsunamiDataPack_en.zip

For each buoy 801 802 803 804 806 807:
  * position = median GPS latitude/longitude before the earthquake (written to gauges.csv),
  * eta = GPS altitude minus a least-squares fit of constant + drift + M2 S2 N2 K1 O1 to the 5 days
    before the earthquake (removes geoid height and tide; tohoku.gauges.detide, as for DART),
  * values are medians over 60 s blocks (suppresses wind waves and GPS noise),
  * time = seconds after the origin 2011-03-11 05:46:24 UTC (file times are JST = UTC+9).
Writes nowphas_<code>_detided.txt (t [s], eta [m]) next to this file and the rows in gauges.csv.
Caveats: height is relative to the buoy's GPS reference, so a coseismic shift of the coast or the
buoy is not removed; records stop about 29 min after the earthquake (communication failure), i.e. they cover the first crest only;
site 801 has no usable record and is skipped.
"""
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tohoku.gauges import detide                     # noqa: E402

ORIGIN_JST = datetime(2011, 3, 11, 14, 46, 24)
NAMES = {"801": "Central_Miyagi", "802": "South_Iwate", "803": "North_Miyagi",
         "804": "Central_Iwate", "806": "Fukushima", "807": "North_Iwate"}


def read_site(zf, code):
    name = next(n for n in zf.namelist() if f"DataCenter/{code}_" in n)
    with zf.open(name) as f:
        d = np.loadtxt(f, delimiter=",", dtype=str, usecols=range(8))
    ymd, hms = d[:, 1], d[:, 2]
    good = (ymd != "99999999") & (d[:, 7] == "1") & (d[:, 3].astype(int) > 0)
    t = np.array([(datetime.strptime(a + b, "%Y%m%d%H%M%S") - ORIGIN_JST).total_seconds()
                  for a, b in zip(ymd[good], hms[good])])
    lat = np.degrees(d[good, 4].astype(float) * 1e-11)
    lon = np.degrees(d[good, 5].astype(float) * 1e-11)
    alt = d[good, 6].astype(float) * 1e-3
    return t, lat, lon, alt


def main(zip_path):
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        for code, label in NAMES.items():
            t, lat, lon, alt = read_site(zf, code)
            pre = t < 0
            if (t >= 0).sum() < 60:
                print(f"{code} {label}: fewer than 60 valid records after the earthquake, skipped")
                continue
            blk = np.floor(t / 60.0).astype(int)
            ub = np.unique(blk)
            tb = np.array([t[blk == b].mean() for b in ub])
            zb = np.array([np.median(alt[blk == b]) for b in ub])
            eta = detide(tb, zb, fit_end=-600.0)
            keep = tb >= 0
            out = HERE / f"nowphas_{code}_detided.txt"
            np.savetxt(out, np.column_stack([tb[keep], eta[keep]]), fmt="%.1f %.4f",
                       header=f"NOWPHAS GPS buoy {code} {label}: seconds after 2011-03-11 05:46:24 UTC, detided height [m]")
            lo, la = np.median(lon[pre]), np.median(lat[pre])
            print(f"{code} {label:15s} lon {lo:.4f} lat {la:.4f}  {keep.sum()} points to t = {tb[-1]/60:.0f} min, "
                  f"pre-quake rms {eta[~keep & (tb < -600)].std():.3f} m, max {eta[keep].max():.2f} m")
            rows.append(f"NOWPHAS_{code}_{label},{lo:.4f},{la:.4f},nowphas_{code}_detided.txt")
    reg = HERE / "gauges.csv"
    lines = [l for l in reg.read_text().splitlines() if not l.startswith("NOWPHAS_")]
    reg.write_text("\n".join(lines + rows) + "\n")
    print("updated", reg)


if __name__ == "__main__":
    main(sys.argv[1])
