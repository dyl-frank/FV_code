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
        "flather": open boundary radiating to a far-field state qb = [rho_e, rho_e v_e...]
                 (Flather 1976). The face keeps the interior rho and tangential velocity; the
                 normal velocity is v_e.n + (rho - rho_e) / sqrt(rho_e), i.e. u_n = sqrt(g/h) eta
                 about a state at rest. Outgoing waves leave, the incoming characteristic is
                 driven to the far-field value (unlike "out", which leaves it undamped).
    """
    BCS = ("in", "out", "wall", "flather")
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
        if bc == "flather":
            return self._flather_state(u, n, qb)
        return u.copy()                                    # out

    def _flather_state(self, u, n, qb):
        """Face state of the Flather condition (see the class docstring)."""
        ext = self._prescribed(qb, u)
        rho, _, v = self._split(u)
        rho_e, _, v_e = self._split(ext)
        vn = np.sum(v * n, axis=0)
        vn_f = np.sum(v_e * n, axis=0) + (rho - rho_e) / np.sqrt(np.maximum(rho_e, self.RHO_MIN))
        q = u.copy()
        q[1:] = rho * (v + (vn_f - vn) * n)
        return q

    def f_boundary(self, u, g, n, bc, qb=None, gb=None):
        """Boundary flux-normal, shape (d + 1, ...)."""
        self._check_bc(bc)
        u = np.asarray(u, dtype=float)
        if bc == "wall":
            flux = np.zeros_like(u)
            flux[1:] = 0.5 * u[0] * u[0] * n
            return flux
        if bc == "in":
            state = self._prescribed(qb, u)
        elif bc == "flather":
            state = self._flather_state(u, n, qb)
        else:
            state = u
        return np.einsum("mdk,dk->mk", self.flux_invisc(state), n)


class NavierStokes(MultiVariateCLAW):
    """Compressible Navier-Stokes / Euler equations of an ideal gas (section 2.4).

        rho_t + d_j(rho v_j) = 0
        (rho v_i)_t + d_j(rho v_i v_j + P delta_ij) = d_j(varpi_ij)
        (rho E)_t + d_j((rho E + P) v_j) = d_j(varpi_ij v_i - pi_j)

    with the shear stress and heat flux
        varpi_ij = mu (d_j v_i + d_i v_j - 2/3 d_k v_k delta_ij),   pi_j = -gamma mu / Pr d_j e
        d_j e    = 1/rho [ d_j(rho E) - v . d_j(rho v) - (E - |v|^2) d_j rho ]
    and the ideal gas relations P = (gamma - 1)(rho E - rho |v|^2 / 2), c^2 = gamma P / rho,
    H = (rho E + P) / rho, T = P / (rho R). mu = 0 gives the Euler equations.

    q = [rho, rho v_1, ..., rho v_d, rho E]          (m = d + 2)
    f_invisc(u) = [ rho v^T ; rho v v^T + P I ; rho H v^T ]
    f_visc(u, g) = [ 0 ; varpi ; v^T varpi - pi^T ]  (g = grad q, shape (m, d, ...))
    Wave speeds: v.n - c, v.n, v.n + c.

    gamma, mu, Pr : ratio of specific heats, dynamic viscosity (constant), Prandtl number.
    R             : specific gas constant (only used to report the temperature).

    Boundary conditions (BCS), qb is a 1D array of the prescribed primitive data:
        "supin"     qb = [rho, v_1..v_d, P]   all prescribed
        "supout"    (qb unused)               free outflow
        "subin"     qb = [rho, v_1..v_d]      density, velocity prescribed (adiabatic if mu > 0)
        "subout"    qb = [P]                  pressure prescribed (zero viscous stress if mu > 0)
        "slipwall"  (qb unused)               v.n = 0, zero tangential stress and heat flux
        "stickwall" qb = [v_1..v_d] (default 0)   wall velocity, adiabatic
    "subin" and "slipwall" are the same functions for Euler (mu = 0) and Navier-Stokes.
    """
    BCS = ("supin", "supout", "subin", "subout", "slipwall", "stickwall")
    RHO_MIN = 1e-12
    full_viscous = True        # the solver passes the full (m, d) face gradient to flux_visc

    def __init__(self, mesh, gamma=1.4, mu=0.0, Pr=0.72, R=1.0):
        super().__init__(mesh, n_vars=mesh.dim + 2)
        self.var_names = ["rho"] + [f"rho_v{i + 1}" for i in range(self.d)] + ["rhoE"]
        self.gamma, self.mu, self.Pr, self.R = gamma, mu, Pr, R
        self.nu = 0.0                              # scalar-diffusion hook of the solver is unused here

    # ---------------- state conversion ----------------
    def _field(self, f, lead=()):
        """Evaluate f (function of the cell centers, array or constant) as shape lead + (ncells,)."""
        val = self.eval_at_cell_centers(f) if callable(f) else np.asarray(f, dtype=float)
        if lead and val.ndim == 1 and val.shape[0] == lead[0] and val.shape[0] != self.ncells:
            val = val[:, None]                                   # constant vector (d,)
        return np.broadcast_to(val.reshape(lead + (-1,)) if val.ndim == len(lead) + 1 else val,
                               lead + (self.ncells,)).copy()

    def to_conservative(self, rho, v, P):
        """Psi: primitive (rho (k,), v (d, k), P (k,)) -> conservative (d + 2, k)."""
        rho, v, P = (np.asarray(a, dtype=float) for a in (rho, v, P))
        rhoE = P / (self.gamma - 1.0) + 0.5 * rho * np.sum(v * v, axis=0)
        return np.vstack([rho[None], rho * v, rhoE[None]])

    def set_state(self, rho, v, P):
        """Set q from primitive variables rho, v (d, ncells or (d,)), P; each a function of the
        cell center coordinates, an array or a constant."""
        self.set_initial_condition(self.to_conservative(self._field(rho),
                                                        self._field(v, (self.d,)),
                                                        self._field(P)))

    def _prim(self, u):
        """rho, momentum (d, k), velocity (d, k), pressure (k,)."""
        u = np.asarray(u, dtype=float)
        rho, mom, rhoE = u[0], u[1:-1], u[-1]
        v = mom / np.maximum(rho, self.RHO_MIN)[None]
        P = (self.gamma - 1.0) * (rhoE - 0.5 * np.sum(mom * v, axis=0))
        return rho, mom, v, P

    def _sound_speed(self, rho, P):
        return np.sqrt(np.maximum(self.gamma * P / np.maximum(rho, self.RHO_MIN), 0.0))

    def output_fields(self, Q, F=None):
        rho, mom, v, P = self._prim(Q)
        c = self._sound_speed(rho, P)
        speed = np.linalg.norm(v, axis=0)
        fields = {"rho": rho, "v": v, "P": P, "T": P / (np.maximum(rho, self.RHO_MIN) * self.R),
                  "speed": speed, "mach": speed / np.maximum(c, self.RHO_MIN),
                  "E": Q[-1] / np.maximum(rho, self.RHO_MIN)}
        fields.update({k: val for k, val in super().output_fields(Q, F).items() if k != "rho"})
        return fields

    # ---------------- inviscid part ----------------
    def flux_invisc(self, u):
        """Inviscid flux, shape (d + 2, d, ...)."""
        rho, mom, v, P = self._prim(u)
        flux = np.zeros((self.n_vars, self.d) + rho.shape)
        flux[0] = mom
        for i in range(self.d):
            flux[1 + i] = mom[i] * v
            flux[1 + i, i] += P
        flux[-1] = (np.asarray(u)[-1] + P) * v
        return flux

    def wave_speeds(self, u, n):
        """(lowest, highest) wave speed along n: v.n -+ c."""
        rho, mom, v, P = self._prim(u)
        vn, c = np.sum(v * n, axis=0), self._sound_speed(rho, P)
        return vn - c, vn + c

    def max_wave_speed(self, n, u):
        lo, hi = self.wave_speeds(u, n)
        return np.maximum(np.abs(lo), np.abs(hi))

    def effective_viscosity(self, u):
        """nu_eff = max(4/3, gamma/Pr) mu / rho (used by the time step restriction)."""
        return max(4.0 / 3.0, self.gamma / self.Pr) * self.mu / np.maximum(u[0], self.RHO_MIN)

    # ---------------- viscous part ----------------
    def _stress_heat(self, u, g):
        """varpi (d, d, ...) and pi (d, ...) from the state and its gradient g (m, d, ...)."""
        g = np.asarray(g, dtype=float)
        rho, mom, v, P = self._prim(u)
        rho_s = np.maximum(rho, self.RHO_MIN)
        E = np.asarray(u)[-1] / rho_s
        # v_grad[i, j] = d_j v_i = ((rho v_i)_,j - v_i rho_,j) / rho
        v_grad = (g[1:-1] - v[:, None] * g[0][None]) / rho_s
        div = sum(v_grad[k, k] for k in range(self.d))
        varpi = self.mu * (v_grad + np.swapaxes(v_grad, 0, 1))
        for k in range(self.d):
            varpi[k, k] -= self.mu * 2.0 / 3.0 * div
        e_grad = (g[-1] - np.einsum("i...,ij...->j...", v, g[1:-1])
                  - (E - np.sum(v * v, axis=0))[None] * g[0]) / rho_s
        return varpi, -self.gamma * self.mu / self.Pr * e_grad

    def flux_visc(self, u, g):
        """Viscous flux [0; varpi; v^T varpi - pi^T], shape (d + 2, d, ...)."""
        u = np.asarray(u, dtype=float)
        _, _, v, _ = self._prim(u)
        varpi, pi = self._stress_heat(u, g)
        flux = np.zeros((self.n_vars, self.d) + u.shape[1:])
        if self.mu == 0.0:
            return flux
        flux[1:-1] = varpi
        flux[-1] = np.einsum("i...,ij...->j...", v, varpi) - pi
        return flux

    def _visc_normal(self, kind, u, g, n):
        """Normal viscous flux (d + 2, ...) at a boundary, eq. (44): "adia", "out" or "sym"."""
        out = np.zeros_like(np.asarray(u, dtype=float))
        if self.mu == 0.0:
            return out
        varpi, pi = self._stress_heat(u, g)
        _, _, v, _ = self._prim(u)
        vn = np.einsum("ij...,j...->i...", varpi, n)                  # varpi n
        if kind == "adia":
            out[1:-1] = vn
            out[-1] = np.sum(v * vn, axis=0)
        elif kind == "out":
            out[-1] = -np.sum(pi * n, axis=0)
        else:                                                         # sym: (n^T varpi n) n
            out[1:-1] = np.sum(vn * n, axis=0) * n
        return out

    # ---------------- numerical flux used inside boundary functions ----------------
    def _normal_flux(self, u, n):
        return np.einsum("mdk,dk->mk", self.flux_invisc(u), n)

    def _hll(self, ul, ur, n):
        fl, fr = self._normal_flux(ul, n), self._normal_flux(ur, n)
        lo_l, hi_l = self.wave_speeds(ul, n)
        lo_r, hi_r = self.wave_speeds(ur, n)
        s1, s2 = np.minimum(lo_l, lo_r), np.maximum(hi_l, hi_r)
        star = (s2 * fl - s1 * fr + s1 * s2 * (ur - ul)) / np.where(s2 - s1 == 0.0, 1.0, s2 - s1)
        return np.where(s1 >= 0, fl, np.where(s2 <= 0, fr, star))

    # ---------------- boundary conditions ----------------
    def _qb(self, qb, u, size):
        """Prescribed data as an array broadcast to (size, k)."""
        qb = np.asarray(0.0 if qb is None else qb, dtype=float)
        if qb.ndim < 2:
            qb = qb.reshape(-1, 1)
        return np.broadcast_to(qb, (size, u.shape[1]))

    def q_boundary(self, u, n, bc, qb=None):
        """Boundary state q^B(u, n), eqs. (41), (43)."""
        self._check_bc(bc)
        u = np.asarray(u, dtype=float)
        rho, mom, v, P = self._prim(u)
        d = self.d
        if bc == "supin":
            p = self._qb(qb, u, d + 2)
            return self.to_conservative(p[0], p[1:1 + d], p[1 + d])
        if bc == "subin":
            p = self._qb(qb, u, d + 1)
            return self.to_conservative(p[0], p[1:1 + d], P)
        if bc == "subout":
            return self.to_conservative(rho, v, self._qb(qb, u, 1)[0])
        if bc == "slipwall":
            return self.to_conservative(rho, v - np.sum(v * n, axis=0) * n, P)
        if bc == "stickwall":
            vw = self._qb(np.zeros(d) if qb is None else qb, u, d)
            return self.to_conservative(rho, vw, P)
        return u.copy()                                              # supout

    def f_boundary(self, u, g, n, bc, qb=None, gb=None):
        """Boundary flux-normal f^B(u, g, n), eqs. (41), (43), shape (d + 2, ...). g is the
        gradient built from q^B (see RiemannSolver)."""
        self._check_bc(bc)
        u = np.asarray(u, dtype=float)
        q_b = self.q_boundary(u, n, bc, qb)
        if bc == "supin":
            return self._normal_flux(q_b, n)
        if bc == "supout":
            return self._normal_flux(u, n)
        if bc == "subin":
            return self._hll(u, q_b, n) - self._visc_normal("adia", q_b, g, n)
        if bc == "subout":
            return self._hll(u, q_b, n) - self._visc_normal("out", q_b, g, n)
        if bc == "slipwall":
            rho, mom, v, P = self._prim(u)
            flux = np.zeros_like(u)
            flux[1:-1] = P * n
            return flux - self._visc_normal("sym", q_b, g, n)
        return self._normal_flux(q_b, n) - self._visc_normal("adia", q_b, g, n)   # stickwall


class Euler(NavierStokes):
    """Compressible Euler equations of an ideal gas: Navier-Stokes with mu = 0.

    Same state q = [rho, rho v_1, ..., rho v_d, rho E] and boundary conditions as NavierStokes;
    boundary data may also be given in the nested form (rho_b, v_b, P_b), with v_b a scalar or
    a sequence (e.g. (rho, [v1, v2], P)). "supin" uses all of it; "subin" uses rho_b and v_b
    only (the pressure comes from the interior); "subout" accepts (P_b,) or the nested form.
    """

    def __init__(self, mesh, gamma=1.4, R=1.0):
        super().__init__(mesh, gamma=gamma, mu=0.0, Pr=1.0, R=R)

    @staticmethod
    def _flatten(qb):
        if qb is None:
            return None
        if isinstance(qb, (int, float, np.number)):
            return np.array([float(qb)])
        parts = [np.ravel(np.asarray(p, dtype=float)) for p in qb] if not isinstance(qb, np.ndarray) \
            else [np.ravel(qb.astype(float))]
        return np.concatenate(parts) if parts else None

    def q_boundary(self, u, n, bc, qb=None):
        qb = self._flatten(qb)
        d = self.d
        if qb is not None and qb.size == d + 2:
            if bc == "subin":
                qb = qb[:d + 1]                  # density and velocity only
            elif bc == "subout":
                qb = qb[-1:]                     # pressure only
        return super().q_boundary(u, n, bc, qb)

    def f_boundary(self, u, g, n, bc, qb=None, gb=None):
        return super().f_boundary(u, g, n, bc, qb=self._flatten(qb), gb=gb)


class QuasiOneDEuler(Euler):
    """Quasi-one-dimensional Euler equations through an area variation A(x) (section 2.5).

    q = [A rho, A rho v, A rho E]                (m = 3)
    f_invisc(u) = A [rho v ; rho v^2 + P ; rho H v]
    s = [0 ; P dA/dx ; 0]                        (right-hand side of eq. 45)

    The Euler flux is homogeneous of degree one in q, so flux, wave speeds and the "pressure"
    returned by _prim (which is A P) are inherited from Euler applied to q directly.

    area, dadx : A(x) and dA/dx, functions of x or arrays (ncells,).

    Boundary conditions (BCS), qb in primitive variables (rho_b, v_b, P_b):
        "subin"   density and pressure prescribed, velocity from the interior
        "subout"  pressure prescribed
    """
    BCS = ("subin", "subout")

    def __init__(self, mesh, area, dAdx, gamma=1.4, R=1.0):
        super().__init__(mesh, gamma=gamma, R=R)
        if self.d != 1:
            raise ValueError("quasi-1D Euler is one-dimensional (mesh.dim must be 1)")
        self.var_names = ["A_rho", "A_rho_v", "A_rhoE"]
        self.A = np.array(self._field(area))
        self.dAdx = np.array(self._field(dAdx))

    def source(self, u, g=None):
        """s = [0, P dA/dx, 0], with P = (A P) / A."""
        u = np.asarray(u, dtype=float)
        s = np.zeros_like(u)
        s[1] = self._prim(u)[3] * self.dAdx / self.A
        return s

    def q_boundary(self, u, n, bc, qb=None):
        """Boundary state q^B(u, n), eq. (47)."""
        self._check_bc(bc)
        u = np.asarray(u, dtype=float)
        rho_b, _, P_b = self._qb(self._flatten(qb), u, 3)
        rho, mom, v, AP = self._prim(u)                   # rho and AP carry the factor A
        if bc == "subin":
            return self.A * self.to_conservative(rho_b, v, P_b)
        return self.to_conservative(rho, v, self.A * P_b)             # subout

    def f_boundary(self, u, g, n, bc, qb=None, gb=None):
        """f^B = numerical flux between u and q^B(u, n), eq. (47)."""
        return self._hll(np.asarray(u, dtype=float), self.q_boundary(u, n, bc, qb), n)

    def output_fields(self, Q, F=None):
        fields = super().output_fields(Q / self.A, None)
        fields = {k: v for k, v in fields.items() if k not in self.var_names + ["rho_v1", "rhoE"]}
        fields["A"] = self.A
        fields.update(CLAW.output_fields(self, Q, F))
        return fields
