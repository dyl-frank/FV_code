"""Signed distance functions (negative inside) and their set operations."""
import numpy as np
from matplotlib.path import Path


def dcircle(p, xc, yc, r):
    return np.sqrt((p[:, 0] - xc) ** 2 + (p[:, 1] - yc) ** 2) - r


def dsphere(p, xc, yc, zc, r):
    return np.sqrt((p[:, 0] - xc) ** 2 + (p[:, 1] - yc) ** 2 + (p[:, 2] - zc) ** 2) - r


def drectangle(p, x1, x2, y1, y2):
    return -np.minimum(np.minimum(np.minimum(-y1 + p[:, 1], y2 - p[:, 1]), -x1 + p[:, 0]), x2 - p[:, 0])


def drectangle0(p, x1, x2, y1, y2):
    """Exact distance to a rectangle (also outside, near the corners)."""
    d1 = y1 - p[:, 1]
    d2 = -y2 + p[:, 1]
    d3 = x1 - p[:, 0]
    d4 = -x2 + p[:, 0]
    d5 = np.sqrt(d1 ** 2 + d3 ** 2)
    d6 = np.sqrt(d1 ** 2 + d4 ** 2)
    d7 = np.sqrt(d2 ** 2 + d3 ** 2)
    d8 = np.sqrt(d2 ** 2 + d4 ** 2)
    d = -np.minimum(np.minimum(np.minimum(-d1, -d2), -d3), -d4)
    for ix, dd in [((d1 > 0) & (d3 > 0), d5), ((d1 > 0) & (d4 > 0), d6),
                   ((d2 > 0) & (d3 > 0), d7), ((d2 > 0) & (d4 > 0), d8)]:
        d[ix] = dd[ix]
    return d


def dblock(p, x1, x2, y1, y2, z1, z2):
    return -np.minimum.reduce([-z1 + p[:, 2], z2 - p[:, 2], -y1 + p[:, 1],
                               y2 - p[:, 1], -x1 + p[:, 0], x2 - p[:, 0]])


def dsegment(p, pv):
    """Distance from each point (np, 2) to each segment of the polyline PV
    (nvs, 2). Returns array (np, nvs-1). (MEX file in the MATLAB original.)"""
    p = np.asarray(p, dtype=float)
    pv = np.asarray(pv, dtype=float)
    a = pv[:-1, :][None, :, :]                  # (1, ns, 2)
    v = (pv[1:, :] - pv[:-1, :])[None, :, :]    # (1, ns, 2)
    w = p[:, None, :] - a                       # (np, ns, 2)
    c1 = (v * w).sum(axis=2)
    c2 = (v * v).sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.clip(np.where(c2 > 0, c1 / c2, 0.0), 0.0, 1.0)
    return np.sqrt(((w - t[:, :, None] * v) ** 2).sum(axis=2))


def dpoly(p, pv):
    """Signed distance to the polygon with vertices PV (closed: last == first)."""
    p = np.asarray(p, dtype=float)
    pv = np.asarray(pv, dtype=float)
    ds = dsegment(p, pv)
    d = ds.min(axis=1)
    inside = Path(pv).contains_points(p)
    return np.where(inside, -1.0, 1.0) * d


def ddiff(d1, d2):
    return np.maximum(d1, -d2)


def dintersect(d1, d2):
    return np.maximum(d1, d2)


def dunion(d1, d2):
    return np.minimum(d1, d2)


def _largest_real_root(pol):
    return np.max(np.roots(pol).real)


def dellipse(p, axes):
    """Distance to the ellipse x^2/a^2 + y^2/b^2 = 1 (MEX file in MATLAB)."""
    a, b = axes[0], axes[1]
    d = np.zeros(len(p))
    for ip, (x0, y0) in enumerate(np.asarray(p, dtype=float)):
        t1 = a * a; t2 = b * b; t4 = y0 * y0; t6 = x0 * x0; t8 = t1 * t1
        t9 = t2 * t1; t11 = t2 * t2; t15 = t8 * t2; t16 = t11 * t1
        pol = [1.0, 2.0 * t1 + 2.0 * t2, -t2 * t4 - t1 * t6 + t8 + 4.0 * t9 + t11,
               -2.0 * t9 * t6 - 2.0 * t9 * t4 + 2.0 * t15 + 2.0 * t16,
               -t16 * t6 + t8 * t11 - t15 * t4]
        t = _largest_real_root(pol)
        x = a ** 2 * x0 / (t + a ** 2)
        y = b ** 2 * y0 / (t + b ** 2)
        d[ip] = t * np.sqrt(x ** 2 / a ** 4 + y ** 2 / b ** 4)
    return d


def dellipsoid(p, axes):
    """Distance to the ellipsoid x^2/a^2 + y^2/b^2 + z^2/c^2 = 1 (MEX in MATLAB)."""
    a, b, c = axes[0], axes[1], axes[2]
    d = np.zeros(len(p))
    for ip, (x0, y0, z0) in enumerate(np.asarray(p, dtype=float)):
        t1 = a * a; t2 = b * b; t3 = c * c; t5 = x0 * x0; t6 = t1 * t5; t7 = t1 * t1
        t8 = t1 * t2; t9 = 4.0 * t8; t10 = t2 * t2; t11 = t1 + t2; t14 = t3 * t3
        t15 = y0 * y0; t16 = t2 * t15; t17 = z0 * z0; t18 = t3 * t17; t20 = t7 * t2
        t22 = t1 * t10; t24 = t7 + t9 + t10; t41 = t7 * t10; t42 = t20 + t22
        t60 = (t41 + 4.0 * t42 * t3 + t24 * t14 - t18 * t7 - 4.0 * t18 * t8 - t18 * t10
               - t16 * t7 - 4.0 * t16 * t1 * t3 - t16 * t14 - t6 * t10 - 4.0 * t6 * t2 * t3
               - t6 * t14)
        pol = [1.0,
               2.0 * t1 + 2.0 * t2 + 2.0 * t3,
               -t6 + t7 + t9 + t10 + 4.0 * t11 * t3 + t14 - t16 - t18,
               (2.0 * t20 + 2.0 * t22 + 2.0 * t24 * t3 + 2.0 * t11 * t14 - 2.0 * t16 * t1
                - 2.0 * t16 * t3 - 2.0 * t6 * t2 - 2.0 * t6 * t3 - 2.0 * t18 * t1 - 2.0 * t18 * t2),
               t60,
               (2.0 * t41 * t3 + 2.0 * t42 * t14 - 2.0 * t18 * t20 - 2.0 * t18 * t22
                - 2.0 * t16 * t7 * t3 - 2.0 * t16 * t1 * t14 - 2.0 * t6 * t10 * t3
                - 2.0 * t6 * t2 * t14),
               t41 * t14 - t6 * t10 * t14 - t18 * t41 - t16 * t7 * t14]
        t = _largest_real_root(pol)
        x = a ** 2 * x0 / (t + a ** 2)
        y = b ** 2 * y0 / (t + b ** 2)
        z = c ** 2 * z0 / (t + c ** 2)
        d[ip] = t * np.sqrt(x ** 2 / a ** 4 + y ** 2 / b ** 4 + z ** 2 / c ** 4)
    return d


def huniform(p, *args):
    """Uniform edge length function."""
    return np.ones(len(p))


def hmatrix(p, xx, yy, dd, hh, *args):
    """Edge length from values HH on the meshgrid (XX, YY) (linear interpolation)."""
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((yy[:, 0], xx[0, :]), hh, bounds_error=False)
    return f(np.column_stack([p[:, 1], p[:, 0]]))


def dmatrix(p, xx, yy, dd, *args):
    """Distance from values DD on the meshgrid (XX, YY) (linear interpolation)."""
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((yy[:, 0], xx[0, :]), dd, bounds_error=False)
    return f(np.column_stack([p[:, 1], p[:, 0]]))


def hmatrix3d(p, xx, yy, zz, dd, hh, *args):
    """Edge length from values HH on the ndgrid (XX, YY, ZZ) (linear interpolation)."""
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((xx[:, 0, 0], yy[0, :, 0], zz[0, 0, :]), hh, bounds_error=False)
    return f(p[:, :3])


def dmatrix3d(p, xx, yy, zz, dd, *args):
    """Distance from values DD on the ndgrid (XX, YY, ZZ) (linear interpolation)."""
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((xx[:, 0, 0], yy[0, :, 0], zz[0, 0, :]), dd, bounds_error=False)
    return f(p[:, :3])


def protate(p, phi):
    A = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    return p @ A


def pshift(p, x0, y0):
    p = np.array(p, dtype=float)
    p[:, 0] += x0
    p[:, 1] += y0
    return p
