from inspect import signature
from typing import Callable

import numpy as np


def heaviside(s):
    """H(s) = 1 for s >= 0, 0 for s < 0 (eq. 12)."""
    return np.where(np.asarray(s) >= 0.0, 1.0, 0.0)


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

