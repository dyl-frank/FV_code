from inspect import signature
from typing import Callable

import numpy as np


def heaviside(s):
    """H(s) = 1 for s >= 0, 0 for s < 0 (eq. 12)."""
    return np.where(np.asarray(s) >= 0.0, 1.0, 0.0)

def ddelta(i, j):
    """Dirac Delta function. d(i,j) = 1 if i=j, else d(i,j) = 0"""
    if i==j: return 1
    return 0

class CLAW:
    """Base class: solution storage on a ``mesh.Mesh``.

    Cell data has shape (n_vars, ncells), with cells numbered by the flat index of
    the mesh (for Cartesian meshes use ``mesh.to_grid`` to get (n_vars, *grid_shape)).
    """

    def __init__(self, mesh, n_vars):
        # Useful mesh properties for easy access
        self.mesh = mesh
        self.d = mesh.dim
        self.ncells = mesh.ncells
        self.cell_centers = mesh.cell_centers      # (d, ncells)
        self.cell_volumes = mesh.cell_volumes      # (ncells,)
        self.n_vars = n_vars
        self.var_names = [f"q{i}" for i in range(n_vars)]   # labels of the components of Q

        # Numerical quantities
        self.Q = np.zeros((self.n_vars, self.ncells))
        self.F_invisc = np.zeros((self.n_vars, self.ncells))
        self.F_visc = np.zeros((self.n_vars, self.ncells))
        self.F = np.zeros((self.n_vars, self.ncells))

        # TODO: Store eigenvalues

        # Exact quantities
        self.q = np.zeros((self.n_vars, self.ncells))
        self.f_invisc = np.zeros((self.n_vars, self.ncells))
        self.f_visc = np.zeros((self.n_vars, self.ncells))

    def output_fields(self, Q, F=None) -> dict:
        """Labeled fields written for one snapshot: {name: array}.

        Scalars have shape (ncells,), vectors (d, ncells). The base class writes every
        component of Q under var_names and (if F is given) of the right-hand side F as
        "rhs_<name>". Subclasses override this to add derived quantities of interest.
        """
        fields = {name: np.asarray(Q[i], dtype=float) for i, name in enumerate(self.var_names)}
        if F is not None:
            fields.update({f"rhs_{name}": np.asarray(F[i], dtype=float)
                           for i, name in enumerate(self.var_names)})
        return fields

    def eval_at_cell_centers(self, func: Callable) -> np.ndarray:
        """func(x0, x1, ...) evaluated at the cell centers; returns shape (ncells,) (or (n, ncells))."""
        nargs = len(signature(func).parameters)
        if nargs != self.d:
            raise TypeError(f"expected a function of {self.d} args for a {self.d}D mesh, got {nargs}")
        return np.asarray(func(*self.cell_centers), dtype=float)

    def set_initial_condition(self, ic: np.ndarray | Callable):
        """ic is an array (n_vars, ncells) or a function ic(x0, x1, ...) -> (n_vars, ncells).
        For a single variable the leading axis may be omitted."""
        Q = self.eval_at_cell_centers(ic) if callable(ic) else np.asarray(ic, dtype=float)
        if self.n_vars == 1 and Q.shape == (self.ncells,):
            Q = Q[None]

        if Q.shape != (self.n_vars, self.ncells):
            raise ValueError(f"expected initial condition of shape {(self.n_vars, self.ncells)}, got {Q.shape}")
        self.Q = Q


# ====================================================================
# SCALAR CONSERVATION LAWS
# ====================================================================
class ScalarCLAW(CLAW):
    """Scalar (m = 1) law with diffusion coefficient nu and no source term.

    Shape conventions (trailing "..." are arbitrary point/face axes):
        u, q    : (1, ...)
        g       : (1, d, ...)
        n       : (d, ...)      unit outward normal
        nu      : scalar or (...)
        fluxes  : (1, d, ...)   (projected "normal" fluxes: (1, ...))
    """
    BCS = ()

    def __init__(self, mesh, nu=0.0):
        super().__init__(mesh, n_vars=1)
        self.var_names = ["q"]
        self.nu = self.eval_at_cell_centers(nu) if callable(nu) else nu

    def flux_visc(self, u, g):
        """Viscous flux nu g, shape (1, d, ...)."""
        return self.nu * np.asarray(g, dtype=float)

    def source(self, u, g):
        """Source term s(u, g) = 0."""
        return np.zeros_like(u)

    def _check_bc(self, bc):
        if bc not in self.BCS:
            raise ValueError(f"unknown boundary condition '{bc}'; expected one of {self.BCS}")


class LinearAdvectionDiffusion(ScalarCLAW):
    """Linear advection-diffusion, phi_t + div(phi beta^T - nu grad(phi)^T) = 0 (section 2.1).

    q = phi, f_invisc(u) = u beta^T, f_visc(u, g) = nu g, s = 0, m = 1.

    beta : (d,) or (d, ...) velocity field, in addition to the conventions of ScalarCLAW.
    """
    BCS = ("char", "dbc", "nbc")

    def __init__(self, mesh, beta, nu=0.0):
        super().__init__(mesh, nu)
        if callable(beta):
            self.beta = self.eval_at_cell_centers(beta)
        else:
            self.beta = np.asarray(beta, dtype=float)
        if self.beta.shape[0] != self.d:
            raise ValueError(f"beta must have {self.d} components along its first axis")

    def output_fields(self, Q, F=None):
        fields = super().output_fields(Q, F)
        fields["beta"] = np.broadcast_to(self.beta.reshape(self.d, -1), (self.d, self.ncells))
        return fields

    def face_coeffs(self, nb):
        """Coefficients shared by both sides of the faces (one face per cell, neighbor nb)."""
        if self.beta.ndim < 2 or self.beta.shape[-1] != self.ncells:
            return {}
        return {"beta": 0.5 * (self.beta + self.beta[..., nb])}

    def _beta_n(self, n, beta=None):
        """Projected inviscid Jacobian B(u, n) = beta . n (eq. 3); independent of u.
        beta : optional face values (d, ...) overriding the cell-center field."""
        n = np.asarray(n, dtype=float)
        beta = self.beta if beta is None else np.asarray(beta, dtype=float)
        beta = beta.reshape(beta.shape + (1,) * (n.ndim - beta.ndim))
        return np.sum(beta * n, axis=0)

    def flux_invisc(self, u, beta=None):
        """Inviscid flux u beta^T, shape (1, d, ...)  (eq. 9).
        beta : optional face values (d, ...) overriding the cell-center field."""
        u = np.asarray(u, dtype=float)
        beta = self.beta if beta is None else np.asarray(beta, dtype=float)
        beta = beta.reshape(beta.shape + (1,) * (u.ndim - beta.ndim))[None]
        return u[:, None] * beta

    def max_wave_speed(self, n, u=None, beta=None):
        """Largest eigenvalue magnitude of B(u, n) = beta . n."""
        return np.abs(self._beta_n(n, beta))

    def q_boundary(self, u, n, bc, qb=None):
        """Boundary state q^d(u, n)  (eq. 11)."""
        self._check_bc(bc)
        if bc == "char":
            return qb + heaviside(self._beta_n(n)) * (u - qb)
        if bc == "dbc":
            return np.broadcast_to(qb, u.shape).copy()
        return u.copy()  # nbc

    def f_boundary(self, u, g, n, bc, qb=None, gb=None):
        """Boundary flux-normal f^d(u, g, n)  (eq. 11), shape (1, ...)."""
        self._check_bc(bc)
        bn = self._beta_n(n)
        gn = np.sum(g * n, axis=1)  # g: (1, d, ...), n: (d, ...) -> (1, ...)
        if bc == "char":
            return self.q_boundary(u, n, bc, qb) * bn - self.nu * (1.0 - heaviside(bn)) * gn
        if bc == "dbc":
            return qb * bn - self.nu * gn
        return u * bn - self.nu * gb  # nbc


class Burgers(ScalarCLAW):
    """Burgers' equation, phi_t + pd_x(phi^2 / 2 - nu pd_x(phi)) = 0 (section 2.2).

    q = phi, f_invisc(u) = u^2 / 2, f_visc(u, g) = nu g, s = 0, m = 1, d = 1.

    n is (1, ...) with values -1 or +1, in addition to the conventions of ScalarCLAW.
    """
    BCS = ("char", "dbc", "out")

    def __init__(self, mesh, nu=0.0):
        super().__init__(mesh, nu)
        if self.d != 1:
            raise ValueError("Burgers' equation is one-dimensional (mesh.dim must be 1)")

    def flux_invisc(self, u):
        """Inviscid flux u^2 / 2, shape (1, 1, ...)  (eq. 14)."""
        u = np.asarray(u, dtype=float)
        return (0.5 * u * u)[:, None]

    def _speed_boundary(self, u, n, qb):
        """Wave speed along the outward normal, s(u, n) = (u + qb) n / 2  (eq. 16)."""
        return 0.5 * (u + qb) * n

    def q_boundary(self, u, n, bc, qb=None):
        """Boundary state q^d(u, n)  (eq. 17)."""
        self._check_bc(bc)
        if bc == "char":
            return qb + heaviside(self._speed_boundary(u, n, qb)) * (u - qb)
        if bc == "dbc":
            return np.broadcast_to(qb, u.shape).copy()
        return u.copy()  # out

    def f_boundary(self, u, g, n, bc, qb=None, gb=None):
        """Boundary flux-normal f^d(u, g, n)  (eq. 17), shape (1, ...)."""
        self._check_bc(bc)
        gn = np.sum(g * n, axis=1)  # g: (1, 1, ...), n: (1, ...) -> (1, ...)
        if bc == "char":
            qd = self.q_boundary(u, n, bc, qb)
            return 0.5 * qd * qd * n - self.nu * (1.0 - heaviside(self._speed_boundary(u, n, qb))) * gn
        if bc == "dbc":
            return 0.5 * qb * qb * n - self.nu * gn
        return 0.5 * u * u * n  # out

# ====================================================================
# MULTIVARIATE CONSERVATION LAWS
# ====================================================================
class MultiVariateCLAW(CLAW):
    """System (m > 1) of conservation laws, q_t + div f(q) = s(q).

    Shape conventions (trailing "..." are arbitrary point/face axes):
        u, q    : (m, ...)
        n       : (d, ...)      unit outward normal
        fluxes  : (m, d, ...)   (projected "normal" fluxes: (m, ...))
    """
    BCS = ()

    def __init__(self, mesh, n_vars, nu=0.0):
        super().__init__(mesh, n_vars=n_vars)
        self.nu = nu                              # no viscous flux for these systems yet

    def source(self, u, g=None):
        """Source term s(u, g) = 0."""
        return np.zeros_like(u)

    def _check_bc(self, bc):
        if bc not in self.BCS:
            raise ValueError(f"unknown boundary condition '{bc}'; expected one of {self.BCS}")


class ShallowWater(MultiVariateCLAW):
    """Shallow water equations (section 2.3), with rho = g H and H = eta + h:

        rho_t + div(rho v) = 0
        (rho v_i)_t + sum_j d_j( rho v_i v_j + rho^2 / 2 delta_ij ) = g rho d_i h

    q = [rho, rho v_1, ..., rho v_d]            (m = d + 1)
    f_invisc(u) = [ rho v^T ; rho v v^T + rho^2 / 2 I ]
    s = [0, grav * rho * grad(h)]               (zero for a flat bottom)
    Wave speeds: v.n +- sqrt(rho)  (since c^2 = g H = rho).

    grad_h : None (flat), (d,) or (d, ncells) array, or a function of the cell
             center coordinates returning gradient of h, shape (d, ncells).
    grav   : gravitational acceleration in the source term.

    Boundary conditions (BCS):
        "in"   : prescribed state qb = [rho, rho v...] (the flux is f(qb) . n)
        "out"  : free outflow (flux f(u) . n)
        "wall" : impermeable wall (zero mass flux, pressure flux rho^2/2 n)
    """
    BCS = ("in", "out", "wall")
    RHO_MIN = 1e-12

    def __init__(self, mesh, grad_h=None, grav=9.81):
        super().__init__(mesh, n_vars=mesh.dim + 1)
        self.var_names = ["rho"] + [f"rho_v{i + 1}" for i in range(self.d)]
        self.grav = grav
        self.h = np.zeros(self.ncells)             # depth of the bed below the datum (set_state fills it)
        if grad_h is None:
            self.grad_h = np.zeros((self.d, 1))
        elif callable(grad_h):
            self.grad_h = self.eval_at_cell_centers(grad_h)
        else:
            self.grad_h = np.asarray(grad_h, dtype=float).reshape(self.d, -1)

    def _field(self, f, lead=()):
        """Evaluate f (function of the cell centers, array or constant) as shape lead + (ncells,)."""
        val = self.eval_at_cell_centers(f) if callable(f) else np.asarray(f, dtype=float)
        if val.ndim == len(lead) and val.ndim > 0:
            val = val[..., None]
        return np.broadcast_to(val.reshape(lead + (-1,)) if val.ndim == len(lead) + 1 else val,
                               lead + (self.ncells,))

    def set_state(self, eta, h, v=0.0, grad_h=None):
        """Set q = [rho, rho v] from the free surface elevation eta, the depth h of the
        bed below the datum and the velocity v, with rho = grav (eta + h).

        eta, h : function of the cell center coordinates, an array (ncells,) or a constant.
        v      : function returning (d, ncells) (or (ncells,) if d = 1), an array, or a
                 constant / (d,) vector.
        grad_h : gradient of h for the source term, (d, ncells) or a function of the cell
                 center coordinates. If omitted it is taken by central differences when h is
                 a function, and is zero when h is a constant.
        """
        eta_c, h_c, v_c = self._field(eta), self._field(h), self._field(v, (self.d,))
        rho = self.grav * (eta_c + h_c)
        self.set_initial_condition(np.vstack([rho[None], rho * v_c]))
        self.h = np.array(h_c)

        if grad_h is not None:
            self.grad_h = self.eval_at_cell_centers(grad_h) if callable(grad_h) \
                else np.asarray(grad_h, dtype=float).reshape(self.d, -1)
        elif callable(h):
            x = self.cell_centers
            step = 1e-6 * float(np.min(self.mesh.cell_widths))
            grad = np.empty((self.d, self.ncells))
            for i in range(self.d):
                dx = np.zeros((self.d, 1))
                dx[i] = step
                grad[i] = (np.asarray(h(*(x + dx)), dtype=float)
                           - np.asarray(h(*(x - dx)), dtype=float)) / (2.0 * step)
            self.grad_h = grad
        elif np.ndim(h) == 0:
            self.grad_h = np.zeros((self.d, 1))
        else:
            raise ValueError("pass grad_h when h is given as an array")

    def output_fields(self, Q, F=None):
        """Derived shallow-water quantities, then the conserved variables (rho, rho_v*) and
        their right-hand sides:  H total depth, eta free surface elevation, h bed depth,
        v velocity (vector), speed |v|, froude |v| / sqrt(g H) ... (c = sqrt(rho))."""
        rho, mom, v = self._split(Q)
        H = rho / self.grav
        speed = np.linalg.norm(v, axis=0)
        fields = {
            "H": H,
            "eta": H - self.h,
            "h": np.broadcast_to(self.h, H.shape),
            "v": v,
            "speed": speed,
            "froude": speed / np.maximum(self._celerity(rho), self.RHO_MIN),
        }
        fields.update(super().output_fields(Q, F))
        return fields

    def _split(self, u):
        """rho (k,), momentum (d, k), velocity (d, k)."""
        u = np.asarray(u, dtype=float)
        rho, mom = u[0], u[1:]
        return rho, mom, mom / np.maximum(rho, self.RHO_MIN)

    def _celerity(self, rho):
        return np.sqrt(np.maximum(rho, 0.0))

    def flux_invisc(self, u):
        """Inviscid flux, shape (d + 1, d, ...)."""
        rho, mom, v = self._split(u)
        flux = np.zeros((self.n_vars, self.d) + rho.shape)
        flux[0] = mom
        for i in range(self.d):
            flux[1 + i] = mom[i] * v                       # rho v_i v_j
            flux[1 + i, i] += 0.5 * rho * rho              # + rho^2 / 2 delta_ij
        return flux

    def wave_speeds(self, u, n):
        """(lowest, highest) wave speed along n: v.n -+ sqrt(rho)."""
        rho, mom, v = self._split(u)
        vn, c = np.sum(v * n, axis=0), self._celerity(rho)
        return vn - c, vn + c

    def max_wave_speed(self, n, u):
        """Largest eigenvalue magnitude along n: |v.n| + sqrt(rho)."""
        lo, hi = self.wave_speeds(u, n)
        return np.maximum(np.abs(lo), np.abs(hi))

    def source(self, u, g=None):
        """s = [0, grav rho grad(h)]."""
        u = np.asarray(u, dtype=float)
        s = np.zeros_like(u)
        s[1:] = self.grav * u[0] * self.grad_h
        return s

    def _prescribed(self, qb, u):
        qb = np.asarray(qb, dtype=float)
        return np.broadcast_to(qb[:, None] if qb.ndim == 1 else qb, u.shape)

    def q_boundary(self, u, n, bc, qb=None):
        """Boundary state."""
        self._check_bc(bc)
        u = np.asarray(u, dtype=float)
        if bc == "in":
            return self._prescribed(qb, u).copy()
        if bc == "wall":                                   # mirror the normal velocity
            q = u.copy()
            q[1:] -= 2.0 * np.sum(u[1:] * n, axis=0) * n
            return q
        return u.copy()                                    # out

    def f_boundary(self, u, g, n, bc, qb=None, gb=None):
        """Boundary flux-normal, shape (d + 1, ...)."""
        self._check_bc(bc)
        u = np.asarray(u, dtype=float)
        if bc == "wall":
            flux = np.zeros_like(u)
            flux[1:] = 0.5 * u[0] * u[0] * n
            return flux
        state = self._prescribed(qb, u) if bc == "in" else u
        return np.einsum("mdk,dk->mk", self.flux_invisc(state), n)
