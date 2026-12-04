"""Okada (1985) vertical displacement, shared by tsunami/tsunami.py and the tohoku_uq scripts."""
import numpy as np


def okada_uz(x, y, depth, strike, dip, rake, L, W, slip):
    """Vertical surface displacement [m] of a rectangular dislocation (Okada 1985, Poisson solid).

    x, y   : east / north offsets [m] from the fault centroid's surface projection
    depth  : centroid depth [m];  strike, dip, rake in degrees; L along strike, W down dip.
    """
    st, dp, rk = np.radians([strike, dip, rake])
    sd, cd = np.sin(dp), np.cos(dp)

    # fault-aligned coordinates: X along strike, Y horizontal, perpendicular, toward the dip side
    X = x * np.sin(st) + y * np.cos(st)
    Y = x * np.cos(st) - y * np.sin(st)         # +Y = right of strike = dip direction

    d_bot = depth + 0.5 * W * sd
    Xr = X + 0.5 * L
    Yr = Y - 0.5 * W * cd                       # bottom edge horizontal position (down-dip side)
    Yo = -Yr

    U1, U2 = slip * np.cos(rk), slip * np.sin(rk)
    mu_ratio = 0.5                              # mu / (lambda + mu), Poisson solid

    def f(xi, eta):
        p = Yo * cd + d_bot * sd
        q = Yo * sd - d_bot * cd
        eta = eta - 0.0
        qq = q + 1e-6
        R = np.sqrt(xi**2 + eta**2 + qq**2)
        dt = eta * sd - qq * cd
        Xq = np.sqrt(xi**2 + qq**2)
        xi_ = np.where(np.abs(xi) < 1e-6, 1e-6, xi)
        I4 = mu_ratio / cd * (np.log(R + dt) - sd * np.log(R + eta))
        I5 = mu_ratio * 2.0 / cd * np.arctan(
            (eta * (Xq + qq * cd) + Xq * (R + Xq) * sd) / (xi_ * (R + Xq) * cd))
        uz = 0.0
        if U1 != 0:
            uz += -U1 / (2 * np.pi) * (dt * qq / (R * (R + eta)) + qq * sd / (R + eta) + I4 * sd)
        if U2 != 0:
            uz += -U2 / (2 * np.pi) * (dt * qq / (R * (R + xi_)) + sd * np.arctan(xi_ * eta / (qq * R))
                                       - I5 * sd * cd)
        return uz

    p = Yo * cd + d_bot * sd
    return (f(Xr, p) - f(Xr, p - W) - f(Xr - L, p) + f(Xr - L, p - W))
