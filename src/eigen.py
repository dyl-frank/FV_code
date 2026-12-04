import numpy as np


def shallow_water(u, n):
    u, n = np.asarray(u, float), np.asarray(n, float)
    d = n.size
    rho, v = u[0], u[1:] / u[0]
    vn, c = v @ n, np.sqrt(rho)
    B = np.zeros((d + 1, d + 1))
    B[0, 1:] = n
    B[1:, 0] = rho * n - vn * v
    B[1:, 1:] = np.outer(v, n) + vn * np.eye(d)
    if d == 1:
        lam = np.array([vn - c, vn + c])
        V = np.array([[1.0, 1.0], [v[0] - c * n[0], v[0] + c * n[0]]])
        Vi = np.array([[vn + c, -n[0]], [-vn + c, n[0]]]) / (2.0 * c)
    else:
        g = np.array([-n[1], n[0]])
        lam = np.array([vn - c, vn, vn + c])
        V = np.zeros((3, 3))
        V[0] = [1.0, 0.0, 1.0]
        V[1:, 0], V[1:, 1], V[1:, 2] = v - c * n, g, v + c * n
        Vi = np.zeros((3, 3))
        Vi[0] = [vn + c, *(-n)]
        Vi[1] = [-2.0 * c * (v @ g), *(2.0 * c * g)]
        Vi[2] = [-vn + c, *n]
        Vi /= 2.0 * c
    return B, V, np.diag(lam), Vi


def euler(u, n, gamma=1.4):
    u, n = np.asarray(u, float), np.asarray(n, float)
    d = n.size
    rho, v, rhoE = u[0], u[1:-1] / u[0], u[-1]
    v2, vn, g1 = v @ v, v @ n, gamma - 1.0
    P = g1 * (rhoE - 0.5 * rho * v2)
    H, c = (rhoE + P) / rho, np.sqrt(gamma * P / rho)

    B = np.zeros((d + 2, d + 2))
    B[0, 1:-1] = n
    B[1:-1, 0] = 0.5 * g1 * v2 * n - vn * v
    B[1:-1, 1:-1] = vn * np.eye(d) + np.outer(v, n) - g1 * np.outer(n, v)
    B[1:-1, -1] = g1 * n
    B[-1, 0] = (0.5 * g1 * v2 - H) * vn
    B[-1, 1:-1] = H * n - g1 * vn * v
    B[-1, -1] = gamma * vn

    lam = np.array([vn - c, *([vn] * d), vn + c])
    V = np.zeros((d + 2, d + 2))
    V[0] = [1.0, *n, 1.0]
    V[1:-1, 0] = v - c * n
    V[1:-1, 1:-1] = np.outer(v - n, n) + np.eye(d)
    V[1:-1, -1] = v + c * n
    V[-1, 0] = H - vn * c
    V[-1, 1:-1] = v + (0.5 * v2 - vn) * n
    V[-1, -1] = H + vn * c

    k = 2.0 * c * c / g1
    Vi = np.zeros((d + 2, d + 2))
    Vi[0] = [0.5 * v2 + vn * c / g1, *(-v - c / g1 * n), 1.0]
    Vi[1:-1, 0] = k * (vn * n + n - v) - v2 * n
    Vi[1:-1, 1:-1] = 2.0 * np.outer(n, v) + k * (np.eye(d) - np.outer(n, n))
    Vi[1:-1, -1] = -2.0 * n
    Vi[-1] = [0.5 * v2 - vn * c / g1, *(-v + c / g1 * n), 1.0]
    Vi *= g1 / (2.0 * c * c)
    return B, V, np.diag(lam), Vi
