from inspect import signature
from typing import Callable

import numpy as np


def heaviside(s):
    """H(s) = 1 for s >= 0, 0 for s < 0 (eq. 12)."""
    return np.where(np.asarray(s) >= 0.0, 1.0, 0.0)


class CLAW:
    def __init__(self, inp, mesh):
        # Useful mesh properties for easy access
        self.d = mesh.dim
        self.N = tuple(mesh.ncells)
        self.xc = mesh.xc
        self.dV = mesh.dV
        self.inp = inp
        self.n_vars = inp.n_vars

        # Numerical quantities
        self.Q = np.zeros((self.n_vars, *self.N))
        self.F_invisc = np.zeros((self.n_vars, *self.N))
        self.F_visc = np.zeros((self.n_vars, *self.N))

        # Exact quantities
        self.q = np.zeros((self.n_vars, *self.N))
        self.f_invisc = np.zeros((self.n_vars, *self.N))
        self.f_visc = np.zeros((self.n_vars, *self.N))

    def eval_at_cell_centers(self, func: Callable) -> np.ndarray:
        """func(x0, x1, ...) evaluated on the cell-center grid, indexed (i, j, ...) as xc."""
        nargs = len(signature(func).parameters)
        if nargs != self.d:
            raise TypeError(f"expected a function of {self.d} args for a {self.d}D mesh, got {nargs}")
        return np.asarray(func(*np.meshgrid(*self.xc, indexing="ij")), dtype=float)

    def set_initial_condition(self, ic: np.ndarray | Callable):
        """ic is an array (n_vars, *N) or a function ic(x0, x1, ...) -> (n_vars, *N)."""
        Q = self.eval_at_cell_centers(ic) if callable(ic) else np.asarray(ic, dtype=float)

        if Q.shape != (self.n_vars, *self.N):
            raise ValueError(f"expected initial condition of shape {(self.n_vars, *self.N)}, got {Q.shape}")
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

    def __init__(self, inp, mesh, nu=0.0):
        super().__init__(inp, mesh)
        if self.n_vars != 1:
            raise ValueError(f"{type(self).__name__} is a scalar PDE (n_vars must be 1)")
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

    def __init__(self, inp, mesh, beta, nu=0.0):
        super().__init__(inp, mesh, nu)
        self.beta = np.asarray(beta, dtype=float)
        if self.beta.shape[0] != self.d:
            raise ValueError(f"beta must have {self.d} components along its first axis")

    def _beta_n(self, n):
        """Projected inviscid Jacobian B(u, n) = beta . n (eq. 3); independent of u."""
        n = np.asarray(n, dtype=float)
        beta = self.beta.reshape(self.beta.shape + (1,) * (n.ndim - self.beta.ndim))
        return np.sum(beta * n, axis=0)

    def flux_invisc(self, u):
        """Inviscid flux u beta^T, shape (1, d, ...)  (eq. 9)."""
        u = np.asarray(u, dtype=float)
        beta = self.beta.reshape(self.beta.shape + (1,) * (u.ndim - self.beta.ndim))[None]
        return u[:, None] * beta

    def max_wave_speed(self, n):
        """Largest eigenvalue magnitude of B(u, n) = beta . n."""
        return np.abs(self._beta_n(n))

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

    def __init__(self, inp, mesh, nu=0.0):
        super().__init__(inp, mesh, nu)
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
# VECTOR CONSERVATION LAWS
# ====================================================================
class VectorCLAW(CLAW):
    """System (m > 1) of conservation laws; the base for SWE and Navier-Stokes (sections 2.3-2.4).

    Subclasses must provide flux_invisc, q_boundary, f_boundary and max_wave_speed. The viscous
    flux and source term default to zero (inviscid, unforced) and are overridden as needed.

    Shape conventions (trailing "..." are arbitrary point/face axes):
        u, q    : (m, ...)
        g       : (m, d, ...)
        n       : (d, ...)      unit outward normal
        fluxes  : (m, d, ...)   (projected "normal" fluxes: (m, ...))
        source  : (m, ...)
    """
    BCS = ()

    def __init__(self, inp, mesh):
        super().__init__(inp, mesh)
        if self.n_vars < 2:
            raise ValueError(f"{type(self).__name__} is a system of PDEs (n_vars must be > 1)")


    def flux_visc(self, u, g):
        """Viscous flux f_visc(u, g), shape (m, d, ...); zero unless overridden."""
        return np.zeros((self.n_vars, self.d, *np.shape(u)[1:]))

    def q_boundary(self, u, n, bc, **bdata):
        """Boundary state q^d(u, n), shape (m, ...)."""
        raise NotImplementedError

    def _check_bc(self, bc):
        if bc not in self.BCS:
            raise ValueError(f"unknown boundary condition '{bc}'; expected one of {self.BCS}")


class ShallowWater(VectorCLAW):
    """Shallow water equations, d <= 2 (section 2.3).

    q = (rho, rho v), f_invisc(u) = [rho v^T; rho v v^T + (rho^2 / 2) I], f_visc = 0,
    s(u) = (0, grav rho grad(h)), m = d + 1, with geopotential rho = grav H and channel depth h.
    The pressure is P = rho^2 / 2, so no equation of state is needed.

    grad_h : (d,) or (d, ...) gradient of the channel bed depth h, or a function
             grad_h(x0, ...) -> (d, *N) evaluated at cell centers; None for a flat bed.
    """
    BCS = ("in", "out", "wall")

    def __init__(self, inp, mesh, grav=9.812, grad_h=None):
        super().__init__(inp, mesh)
        if self.d > 2:
            raise ValueError(f"ShallowWater requires d <= 2, got d = {self.d}")
        if self.n_vars != self.d + 1:
            raise ValueError(f"ShallowWater requires n_vars = d + 1 = {self.d + 1}, got {self.n_vars}")

        self.grav = grav
        if callable(grad_h):
            grad_h = self.eval_at_cell_centers(grad_h)
        self.grad_h = None if grad_h is None else np.asarray(grad_h, dtype=float)

    def flux_invisc(self, u):
        """Inviscid flux, shape (d + 1, d, ...)  (eq. 20)."""
        u = np.asarray(u, dtype=float)
        rho, mom = u[0], u[1:]
        eye = np.eye(self.d).reshape((self.d, self.d) + (1,) * (u.ndim - 1))

        f = np.empty((self.n_vars, self.d, *u.shape[1:]))
        f[0] = mom
        f[1:] = mom[:, None] * mom[None, :] / rho + 0.5 * rho * rho * eye
        return f

    def source(self, u, g=None):
        """Bed-slope source (0, grav rho grad(h)), shape (d + 1, ...)  (eq. 20)."""
        s = np.zeros_like(u, dtype=float)
        if self.grad_h is not None:
            s[1:] = self.grav * u[0] * self.grad_h
        return s

    def max_wave_speed(self, u, n):
        """Largest eigenvalue magnitude |v . n| + sqrt(rho) of B(u, n)  (eqs. 22-23)."""
        rho, mom = u[0], u[1:]
        return np.abs(np.sum(mom * n, axis=0) / rho) + np.sqrt(rho)

    @staticmethod
    def _as_state(qb, u):
        """Boundary state qb, (m,) or (m, ...), broadcast to the shape of u."""
        qb = np.asarray(qb, dtype=float)
        return np.broadcast_to(qb.reshape(qb.shape + (1,) * (u.ndim - qb.ndim)), u.shape)

    def q_boundary(self, u, n, bc, qb=None):
        """Boundary state q^d(u, n)  (eq. 25)."""
        self._check_bc(bc)
        if bc == "in":
            return self._as_state(qb, u).copy()
        if bc == "out":
            return u.copy()

        # wall: keep rho, remove the normal momentum (rho v_tan = rho v - (rho v . n) n)
        q = u.copy()
        q[1:] = u[1:] - np.sum(u[1:] * n, axis=0) * n
        return q

    def f_boundary(self, u, g, n, bc, qb=None):
        """Boundary flux-normal f^d(u, g, n), shape (d + 1, ...)  (eq. 25)."""
        self._check_bc(bc)
        if bc == "in":
            return np.sum(self.flux_invisc(self._as_state(qb, u)) * n, axis=1)
        if bc == "out":
            return np.sum(self.flux_invisc(u) * n, axis=1)

        # wall: (0, (rho^2 / 2) n)
        f = np.zeros_like(u, dtype=float)
        f[1:] = 0.5 * u[0] * u[0] * n
        return f
