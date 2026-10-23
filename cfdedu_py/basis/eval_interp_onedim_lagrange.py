import numpy as np


def eval_interp_onedim_lagrange(xk, x):
    """Lagrange interpolation functions on the nodes XK (NV,) evaluated at the
    points X (NX,).

    Returns Q (NV, 2, NX): Q[i, 0, j] = phi_i(X[j]), Q[i, 1, j] = phi_i'(X[j])."""
    xk = np.asarray(xk, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    nv, nx = xk.size, x.size

    Q = np.ones((nv, nx))
    dQ = np.zeros((nv, nx))
    for j in range(nv):
        for i in range(nv):
            if i == j:
                continue
            Q[j, :] *= (x - xk[i]) / (xk[j] - xk[i])

            tmp = np.ones(nx)
            for m in range(nv):
                if m == j or m == i:
                    continue
                tmp = tmp * (x - xk[m]) / (xk[j] - xk[m])
            dQ[j, :] += tmp / (xk[j] - xk[i])
    return np.stack([Q, dQ], axis=1)
