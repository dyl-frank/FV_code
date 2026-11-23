import numpy as np
import Reconstruct

# TODO (not now): Flux limiter / higher-order reconstruction


class RiemannSolver:
    def __init__(self, claw, type: str = "rusanov", bc: dict | None = None, p=1):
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
        self.p = p
        if p not in (1, 2):
            raise ValueError("Reconstruction order p must be 1 or 2 (piecewise constant or linear).")

        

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
            return np.broadcast_to(self.claw.max_wave_speed(n, u), u.shape[-1:])
        return np.abs(u).max(axis=0)                      # e.g. Burgers: |u|

    def _nu(self, nb):
        """Diffusion coefficient at the faces (average of the two cells if nu varies)."""
        nu = np.asarray(getattr(self.claw, "nu", 0.0), dtype=float)
        return nu if nu.ndim == 0 else 0.5 * (nu + nu[..., nb])

    # ----------------------------------------------------------------
    # Numerical fluxes: (ql, qr, n) -> F_n, shape (n_vars, k)
    # ----------------------------------------------------------------
    def solve_F_Rusanov(self, ql, qr, n):
        s = np.maximum(self._wave_speed(ql, n), self._wave_speed(qr, n))
        return 0.5 * (self._normal_flux(ql, n) + self._normal_flux(qr, n)) - 0.5 * s * (qr - ql)

    def solve_F_HLL(self, ql, qr, n):
        fl, fr = self._normal_flux(ql, n), self._normal_flux(qr, n)
        # left / right wave speed estimates
        if hasattr(self.claw, "wave_speeds"):                 # systems: v.n -+ c
            lo_l, hi_l = self.claw.wave_speeds(ql, n)
            lo_r, hi_r = self.claw.wave_speeds(qr, n)
            s1, s2 = np.minimum(lo_l, lo_r), np.maximum(hi_l, hi_r)
        else:
            s1 = np.minimum(self._signed_speed(ql, n), self._signed_speed(qr, n))
            s2 = np.maximum(self._signed_speed(ql, n), self._signed_speed(qr, n))
        denom = np.where(s2 - s1 == 0.0, 1.0, s2 - s1)
        star = (s2 * fl - s1 * fr + s1 * s2 * (qr - ql)) / denom
        return np.where(s1 >= 0, fl, np.where(s2 <= 0, fr, star))

    def solve_F_Roe(self, ql, qr, n):
        raise NotImplementedError("Roe solver not implemented yet")

    def ApplyFluxLimiter(self):
        pass

    # ----------------------------------------------------------------
    # Right-hand side
    # ----------------------------------------------------------------
    def solve_F(self, Q):
        mesh, claw = self.mesh, self.claw
        rhs = np.zeros_like(Q)
        QL, QR , Qbottom, Qtop= Reconstruct.reconstruct(Q, mesh, p=self.p)  # left and right face values
        face_states = [(QL,QR)]
        if mesh.dim ==2:
            face_states.append((Qbottom, Qtop))

        for f in range(mesh.nfaces):
            nb = mesh.neighbor_cell[f]
            n = mesh.face_normals[:, f]                   # (d, ncells)

            # Everything is evaluated on all cells (so spatially varying claw
            # coefficients like beta(x), nu(x) line up with n), then selected by mask.
            i = nb >= 0
            nb_safe = np.where(i, nb, np.arange(mesh.ncells))

            axis = f % mesh.dim
            is_upper_face = f >= mesh.dim
            lower_state, upper_state = face_states[axis]

            qminus = upper_state if is_upper_face else lower_state
            qplus_state = lower_state if is_upper_face else upper_state
            qplus = qplus_state[:, nb_safe]

            flux = self._numerical_flux(qminus, qplus, n)                 # interior (and periodic) faces
            
            # Viscous flux  -nu dq/dn, two-point gradient across the face.
            # d = distance between the two cell centers along n (V / A per cell).
            hl = mesh.cell_volumes / mesh.face_areas[f]
            hr = hl[nb_safe]
            nu = self._nu(nb_safe)
            flux = flux - nu * (Q[:, nb_safe] - Q) / (0.5 * (hl + hr))

            # boundary faces
            b = ~i
            if b.any():
                flux = np.where(b, self._normal_flux(Q, n), flux)     # default: outflow
                for label, (name, qb) in self.bc.items():
                    m = mesh.boundary_labels[f] == label
                    if m.any():
                        # one-sided gradient from the cell center to the boundary face (distance hl/2)
                        q_face = claw.q_boundary(Q, n, name, qb=qb)
                        g = ((q_face - Q) / (0.5 * hl))[:, None, :] * n[None]     # (n_vars, d, ncells)
                        flux = np.where(m, claw.f_boundary(Q, g, n, name, qb=qb, gb=0.0), flux)

            rhs -= flux * mesh.face_areas[f] / mesh.cell_volumes
        return rhs + claw.source(Q, None)


# backwards-compatible name
RiemannSolvers = RiemannSolver
