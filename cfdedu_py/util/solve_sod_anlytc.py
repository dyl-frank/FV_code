import numpy as np


def solve_sod_anlytc(x, T):
    """Analytical solution to Sod's shock tube at points x and time T.

    Returns (rho, Sh, St, vs, Sr): density at (x, T), head/tail of the
    rarefaction, velocity in the "star" region, and shock speed."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    xt = (x - 0.5) / T
    rho = np.zeros(xt.size)

    # Left/right states
    gamma = 1.4
    rl, vl, pl = 1.0, 0.0, 1.0
    rr, vr, pr = 0.125, 0.0, 0.1
    cl = np.sqrt(gamma * pl / rl)
    cr = np.sqrt(gamma * pr / rr)

    # "Star" states; usually from an iterative method, tabulated here
    vs = 0.92745
    ps = 0.30313

    # Left rarefaction
    rsl = rl * (ps / pl) ** (1 / gamma)
    cs = np.sqrt(gamma * ps / rsl)
    Sh = vl - cl
    St = vs - cs

    # Right shock
    rsr = rr * (ps / pr + (gamma - 1) / (gamma + 1)) / ((gamma - 1) / (gamma + 1) * ps / pr + 1)
    Sr = vr + cr * np.sqrt((gamma + 1) * ps / 2 / gamma / pr + (gamma - 1) / 2 / gamma)

    # Left side of contact
    idx0 = xt <= Sh
    idx1 = (xt > Sh) & (xt <= St)
    idx2 = (xt > St) & (xt <= vs)
    rho[idx0] = rl
    rho[idx1] = rl * (2 / (gamma + 1) + (gamma - 1) / (gamma + 1) / cl * (vl - xt[idx1])) ** (2 / (gamma - 1))
    rho[idx2] = rsl

    # Right side of contact
    idx0 = (xt > vs) & (xt <= Sr)
    idx1 = xt > Sr
    rho[idx0] = rsr
    rho[idx1] = rr

    return rho, Sh, St, vs, Sr
