"""Signed distance function structures (``fd`` : function of points (N, 2), ``pars``)."""
import numpy as np

from cfdedu_py.util.struct import struct
from cfdedu_py.mesh.distmesh.distance_functions import (dcircle, ddiff, dintersect, dpoly,
                                                        drectangle)


def create_sgndist_regpoly0(cfg):
    """Signed distance function of regular polygon with CFG+3 vertices."""
    npt = cfg + 3
    th = np.linspace(0, 2 * np.pi, npt + 1) + np.pi / 2
    xy = np.array([np.cos(th), np.sin(th)])

    fd = lambda p: dpoly(p, xy.T)
    pars = struct(r=1, xy=xy)
    return struct(fd=fd, pars=pars)


def create_sgndist_frwdstp0(cfg):
    """Signed distance function of forward step."""
    if cfg == 0:
        x1, x2, x3 = 0, 0.6, 3
        y1, y2, y3 = 0, 0.2, 1
    else:
        raise ValueError(f"cfg = {cfg} not supported")

    fd = lambda p: ddiff(drectangle(p, 0, 3, 0, 1), drectangle(p, 0.6, 3, 0, 0.2))
    pars = struct(x1=x1, x2=x2, x3=x3, y1=y1, y2=y2, y3=y3)
    return struct(fd=fd, pars=pars)


def create_sgndist_nacasym0(cfg):
    """Signed distance function of NACA0012."""
    if cfg == 0:
        num, circx, circr = 12, 0.5, 2
    elif cfg == 1:
        num, circx, circr = 12, 0.5, 5
    elif cfg == 2:
        num, circx, circr = 12, 0.5, 10
    else:
        raise ValueError(f"cfg = {cfg} not supported")

    a = 5 * (num / 100) * np.array([0.2969, -0.1260, -0.3516, 0.2843, -0.1036])
    poly = [a[4], a[3], a[2], a[1], 0]          # polyval([a(5:-1:2), 0], x)
    yfcn = lambda x: a[0] * np.sqrt(x) + np.polyval(poly, x)
    fd = lambda p: dintersect(
        drectangle(p, circx - circr, circx + circr, 0, circr),
        ddiff(dcircle(p, circx, 0, circr),
              (np.abs(p[:, 1]) - np.polyval(poly, p[:, 0])) ** 2 - a[0] ** 2 * p[:, 0]))

    pars = struct(num=num, circx=circx, circr=circr, yfcn=yfcn)
    return struct(fd=fd, pars=pars)


def create_sgndist_curve_diff(xy_outer, *xy_inner):
    """Signed distance function from numeric curves: the outer curve with the
    inner curves cut away. Each curve is an array (2, N)."""
    def fd(p):
        d = dpoly(p, np.asarray(xy_outer).T)
        for xy in xy_inner:
            d = ddiff(d, dpoly(p, np.asarray(xy).T))
        return d

    pars = struct(xy_outer=xy_outer, xy_inner=list(xy_inner))
    return struct(fd=fd, pars=pars)
