import numpy as np

# TODO (not now): Flux limiter / higher-order reconstruction


class RiemannSolver:
    """First-order finite-volume right-hand side for a CLAW on a mesh.Mesh.

    solve_F(Q) returns dQ/dt = -(1/V) sum_faces A_f F_n, shape (n_vars, ncells).
    F_n is the inviscid numerical flux chosen by `type`:
        "rusanov" : local Lax-Friedrichs   (solve_F_Rusanov)
        "hll"     : HLL two-wave solver    (solve_F_HLL)
        "roe"     : not implemented yet    (solve_F_ROE)
    The viscous flux is not included yet.

    bc : optional dict {boundary label: (bc name, qb)} using the claw's
        f_boundary (e.g. {1: ("dbc", 0.0), 2: ("char", 0.0)}). Boundary faces
        whose label is not listed use simple outflow (the interior flux).
    """

    def __init__(self, claw, type: str = "rusanov", bc: dict | None = None):
        self.claw = claw
        self.mesh = claw.mesh
        self.bc = bc or {}

        self.type = type.lower()
        solvers = {
            "rusanov": self.solve_F_Rusanov,
            "hll": self.solve_F_HLL,
            "roe": self.solve_F_Roe,
        }
        if self.type not in solvers:
            raise ValueError(f"Unknown Riemann solver '{type}'. Choose from {sorted(solvers)}")
        self._numerical_flux = solvers[self.type]

    # ----------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------
    def _normal_flux(self, u, n):
        """f_invisc(u) . n, shape (n_vars, k)."""
        return np.einsum("mdk,dk->mk", self.claw.flux_invisc(u), n)

    def _signed_speed(self, u, n):
        """Wave speed along n, shape (k,) (scalar laws: beta.n or u n)."""
        if hasattr(self.claw, "_beta_n"):
            return np.broadcast_to(self.claw._beta_n(n), u.shape[-1:])
        return u[0] * n[0]                                # Burgers

    def _wave_speed(self, u, n):
        """Largest wave-speed magnitude along n, shape (k,)."""
        if hasattr(self.claw, "max_wave_speed"):
            return np.broadcast_to(self.claw.max_wave_speed(n), u.shape[-1:])
        return np.abs(u).max(axis=0)                      # e.g. Burgers: |u|

    # ----------------------------------------------------------------
    # Numerical fluxes: (uL, uR, n) -> F_n, shape (n_vars, k)
    # ----------------------------------------------------------------
    def solve_F_Rusanov(self, uL, uR, n):
        s = np.maximum(self._wave_speed(uL, n), self._wave_speed(uR, n))
        return 0.5 * (self._normal_flux(uL, n) + self._normal_flux(uR, n)) - 0.5 * s * (uR - uL)

    def solve_F_HLL(self, uL, uR, n):
        fl, fr = self._normal_flux(uL, n), self._normal_flux(uR, n)
        lam_l, lam_r = self._signed_speed(uL, n), self._signed_speed(uR, n)
        s1 = np.minimum(lam_l, lam_r)                     # left / right wave speed estimates
        s2 = np.maximum(lam_l, lam_r)
        denom = np.where(s2 - s1 == 0.0, 1.0, s2 - s1)
        star = (s2 * fl - s1 * fr + s1 * s2 * (uR - uL)) / denom
        return np.where(s1 >= 0, fl, np.where(s2 <= 0, fr, star))

    def solve_F_Roe(self, uL, uR, n):
        raise NotImplementedError("Roe solver not implemented yet")

    def ApplyFluxLimiter(self):
        pass

    # ----------------------------------------------------------------
    # Right-hand side
    # ----------------------------------------------------------------
    def solve_F(self, Q):
        mesh, claw = self.mesh, self.claw
        rhs = np.zeros_like(Q)
        for f in range(mesh.nfaces):
            nb = mesh.neighbor_cell[f]
            n = mesh.face_normals[:, f]                   # (d, ncells)
            flux = np.empty_like(Q)

            # interior (and periodic) faces
            i = nb >= 0
            flux[:, i] = self._numerical_flux(Q[:, i], Q[:, nb[i]], n[:, i])

            # boundary faces
            b = ~i
            if b.any():
                flux[:, b] = self._normal_flux(Q[:, b], n[:, b])      # default: outflow
                for label, (name, qb) in self.bc.items():
                    m = mesh.boundary_labels[f] == label
                    if m.any():
                        u, nm = Q[:, m], n[:, m]
                        g = np.zeros((u.shape[0], mesh.dim, u.shape[-1]))
                        flux[:, m] = claw.f_boundary(u, g, nm, name, qb=qb, gb=0.0)

            rhs -= flux * mesh.face_areas[f] / mesh.cell_volumes
        return rhs


# backwards-compatible name
RiemannSolvers = RiemannSolver
