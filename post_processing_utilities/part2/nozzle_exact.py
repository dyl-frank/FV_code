"""Exact steady solution of T13 (choked parabolic nozzle with a normal shock), gamma = 1.4.

Inlet static state rho = P = 1, outlet static pressure 0.7. The throat (x = 5, area mu) is
sonic, so the inlet Mach number follows from A_in / mu; the shock position is the one for
which the subsonic exit pressure equals 0.7.
"""
import numpy as np
from scipy.optimize import brentq

import cases

G = cases.GAMMA
P_IN, RHO_IN, P_OUT, A_END = 1.0, 1.0, 0.7, 3.0


def area_ratio(M):
    return ((2.0 / (G + 1.0)) * (1.0 + 0.5 * (G - 1.0) * M * M)) ** ((G + 1.0) / (2.0 * (G - 1.0))) / M


def mach(ratio, supersonic):
    if ratio <= 1.0 + 1e-12:
        return 1.0
    lo, hi = (1.0, 50.0) if supersonic else (1e-8, 1.0)
    return brentq(lambda M: area_ratio(M) - ratio, lo, hi, xtol=1e-14)


def stagnation_factor(M):
    return 1.0 + 0.5 * (G - 1.0) * M * M


def shock_total_pressure_ratio(M):
    a = ((G + 1.0) * M * M / ((G - 1.0) * M * M + 2.0)) ** (G / (G - 1.0))
    b = ((G + 1.0) / (2.0 * G * M * M - (G - 1.0))) ** (1.0 / (G - 1.0))
    return a * b


def solve(mu, x):
    """dict with rho, v, P, M at the points x, plus x_shock and M_shock."""
    M_in = mach(A_END / mu, False)
    p0 = P_IN * stagnation_factor(M_in) ** (G / (G - 1.0))
    T0 = P_IN / RHO_IN * stagnation_factor(M_in)

    def exit_pressure(p02):
        Me = mach(A_END / (mu * p0 / p02), False)
        return p02 * stagnation_factor(Me) ** (-G / (G - 1.0)) - P_OUT

    p02 = brentq(exit_pressure, p0 * mu / A_END * 1.000001, p0, xtol=1e-14)
    M1 = brentq(lambda M: shock_total_pressure_ratio(M) - p02 / p0, 1.0 + 1e-10, 20.0, xtol=1e-14)
    A_s = mu * area_ratio(M1)
    xs = brentq(lambda s: cases.area(mu, s) - A_s, 5.0, 10.0, xtol=1e-14)

    x = np.asarray(x, float)
    M, pt = np.empty_like(x), np.where(x < xs, p0, p02)
    for i, xi in enumerate(x):
        astar = mu if xi < xs else mu * p0 / p02
        M[i] = mach(cases.area(mu, xi) / astar, 5.0 < xi < xs)
    f = stagnation_factor(M)
    P = pt * f ** (-G / (G - 1.0))
    rho = pt / T0 * f ** (-1.0 / (G - 1.0))
    return dict(rho=rho, v=M * np.sqrt(G * P / rho), P=P, M=M, x_shock=xs, M_shock=M1)
