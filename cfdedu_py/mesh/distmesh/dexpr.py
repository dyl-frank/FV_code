import numpy as np


def dexpr(p, fin, nit=20, alpha=0.1):
    """Distance to the implicit curve fin(x, y) = 0, FIN a sympy-parsable
    expression string in x and y. (The MATLAB original used Maple; sympy is
    required here.)"""
    try:
        import sympy as sp
    except ImportError as err:
        raise ImportError("dexpr requires sympy (pip install sympy)") from err

    X, Y = sp.symbols("x y")
    f_ = sp.sympify(fin)
    lam = lambda e: sp.lambdify((X, Y), e, "numpy")
    f, fx, fy = lam(f_), lam(sp.diff(f_, X)), lam(sp.diff(f_, Y))
    fxx, fyy, fxy = lam(sp.diff(f_, X, 2)), lam(sp.diff(f_, Y, 2)), lam(sp.diff(f_, X, Y))

    x0, y0 = p[:, 0], p[:, 1]
    x, y = x0.copy(), y0.copy()
    for _ in range(nit):
        cf, cfx, cfy = f(x, y), fx(x, y), fy(x, y)
        cfxx, cfxy, cfyy = fxx(x, y), fxy(x, y), fyy(x, y)
        F1 = cf
        F2 = (x - x0) * cfy - (y - y0) * cfx
        J11 = cfx
        J12 = cfy
        J21 = cfy + (x - x0) * cfxy - (y - y0) * cfxx
        J22 = -cfx - (y - y0) * cfxy + (x - x0) * cfyy
        detJ = J11 * J22 - J12 * J21
        detJ = np.where(detJ == 0, np.inf, detJ)
        x = x - alpha * (J22 * F1 - J21 * F2) / detJ
        y = y - alpha * (-J12 * F1 + J11 * F2) / detJ
    return np.sqrt((x - x0) ** 2 + (y - y0) ** 2) * np.sign(f(x0, y0))
