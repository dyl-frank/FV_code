import numpy as np

from cfdedu_py.util.solve_sod_anlytc import solve_sod_anlytc


def solve_sod_anlytc_forplt(N, T):
    """Analytical solution to Sod's shock tube at time T, evaluating N points
    in the rarefaction. Returns lists (x, rho) of 5 segments for plotting."""
    _, Sh, St, vs, Sr = solve_sod_anlytc(0.5, T)

    # Critical points
    xl = 0.0
    xh = 0.5 + Sh * T
    xt = 0.5 + St * T
    xrar = np.linspace(xh, xt, N)
    xs1 = 0.5 + vs * T
    xs2 = 0.5 + Sr * T
    xr = 1.0

    # Evaluation points and solution at critical points
    x, rho = [], []
    x.append(np.array([xl, xh]));   rho.append(solve_sod_anlytc([xl, xh - 1e-6], T)[0])
    x.append(xrar);                 rho.append(solve_sod_anlytc(xrar, T)[0])
    x.append(np.array([xt, xs1]));  rho.append(solve_sod_anlytc([xt + 1e-6, xs1 - 1e-6], T)[0])
    x.append(np.array([xs1, xs2])); rho.append(solve_sod_anlytc([xs1 + 1e-6, xs2 - 1e-6], T)[0])
    x.append(np.array([xs2, xr]));  rho.append(solve_sod_anlytc([xs2 + 1e-6, xr - 1e-6], T)[0])
    return x, rho
