"""Checks: (1) okada_uz against Okada (1985) Table 2, case 2;
(2) sampled seafloor deformation against published source models.

usage: python check_priors.py [DIR_WITH_*.txydz]
"""
import glob, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tohoku import priors as tp                     # noqa: E402
from tohoku.geo import M_PER_DEG, local_xy           # noqa: E402
from tohoku.okada import okada_uz                    # noqa: E402


def benchmark():
    d_bot, dip, L, W = 4.0, 70.0, 3.0, 2.0
    sd, cd = np.sin(np.radians(dip)), np.cos(np.radians(dip))
    x, y = np.array([2.0 - L / 2]), np.array([3.0 - W / 2 * cd])
    for name, rake, ref in (("strike-slip", 0.0, -2.747e-3), ("dip-slip", 90.0, -3.564e-2)):
        uz = okada_uz(x, y, d_bot - W / 2 * sd, 90.0, dip, rake, L, W, 1.0)[0]
        print(f"Okada benchmark {name:11s}: uz = {uz:.4e}   published {ref:.3e}")


def stats(dz, area):
    return np.array([dz.max(), dz.min(), (dz * area)[dz > 0].sum() / 1e9,
                     (dz * area)[dz < 0].sum() / 1e9])


def main():
    benchmark()
    lon, lat = np.meshgrid(np.arange(135, 150.001, 0.05), np.arange(30, 45.001, 0.05))
    area = (M_PER_DEG * 0.05) ** 2 * np.cos(np.radians(lat))

    def run(c):
        x, y = local_xy(lon, lat, c["lon"], c["lat"])
        return stats(okada_uz(x, y, c["depth"], c["strike"], c["dip"], c["rake"],
                              c["length"], c["width"], c["slip"]), area)

    s = tp.sample(500, seed=1)
    ens = np.array([run({k: v[i] for k, v in s.items()}) for i in range(500)])
    assert np.isfinite(ens).all()
    base = run(tp.BASE)

    pub = {}
    if len(sys.argv) > 1:
        for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.txydz"))):
            a = np.loadtxt(f)
            a = a[a[:, 0] == a[:, 0].max()]
            h = np.diff(np.unique(a[:, 1])).min()
            ar = (M_PER_DEG * h) ** 2 * np.cos(np.radians(a[:, 2]))
            pub[os.path.basename(f)[:-6]] = stats(a[:, 3], ar)

    names = ["max uplift [m]", "max subsidence [m]", "uplift volume [km3]", "subsid. volume [km3]"]
    print(f"\n{'':22s}{'ensemble 2.5 / 50 / 97.5 %':>30s}{'your baseline':>15s}{'published min..max':>24s}")
    for j, n in enumerate(names):
        q = np.percentile(ens[:, j], [2.5, 50, 97.5])
        pr = ""
        if pub:
            v = [p[j] for p in pub.values()]
            pr = f"{min(v):9.1f} .. {max(v):7.1f}"
        print(f"{n:22s}{q[0]:10.1f}{q[1]:10.1f}{q[2]:10.1f}{base[j]:15.1f}{pr:>24s}")
    if pub:
        print(f"({len(pub)} published models: {', '.join(pub)})")


if __name__ == "__main__":
    main()
