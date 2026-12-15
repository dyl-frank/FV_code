import numpy as np
import Reconstruct

# TODO (not now): Flux limiter / higher-order reconstruction


class RiemannSolver:
    def __init__(self, claw, type: str = "rusanov", bc: dict | None = None, p=1,
                 slope_method="minmod"):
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
        self.slope_method = slope_method
        if p not in (1, 2):
            raise ValueError("Reconstruction order p must be 1 or 2 (piecewise constant or linear).")

        

    # ----------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------
    # `face` holds coefficients evaluated once per face (claw.face_coeffs, e.g. a spatially
    # varying beta) so both cells sharing a face compute the same flux (conservation).
    def _face_coeffs(self, nb):
        return self.claw.face_coeffs(nb) if hasattr(self.claw, "face_coeffs") else {}

    def _normal_flux(self, u, n, face=None):
        """f_invisc(u) . n, shape (n_vars, k)."""
        return np.einsum("mdk,dk->mk", self.claw.flux_invisc(u, **(face or {})), n)

    def _signed_speed(self, u, n, face=None):
        """Wave speed along n, shape (k,) (scalar laws: beta.n or u n)."""
        if hasattr(self.claw, "_beta_n"):
            return np.broadcast_to(self.claw._beta_n(n, **(face or {})), u.shape[-1:])
        return u[0] * n[0]                                # Burgers

    def _wave_speed(self, u, n, face=None):
        """Largest wave-speed magnitude along n, shape (k,)."""
        if hasattr(self.claw, "max_wave_speed"):
            return np.broadcast_to(self.claw.max_wave_speed(n, u, **(face or {})), u.shape[-1:])
        return np.abs(u).max(axis=0)                      # e.g. Burgers: |u|

    def _nu(self, nb):
        """Diffusion coefficient at the faces (average of the two cells if nu varies)."""
        nu = np.asarray(getattr(self.claw, "nu", 0.0), dtype=float)
        return nu if nu.ndim == 0 else 0.5 * (nu + nu[..., nb])

    # ----------------------------------------------------------------
    # Numerical fluxes: (ql, qr, n) -> F_n, shape (n_vars, k)
    # ----------------------------------------------------------------
    def solve_F_Rusanov(self, ql, qr, n, face=None):
        s = np.maximum(self._wave_speed(ql, n, face), self._wave_speed(qr, n, face))
        return (0.5 * (self._normal_flux(ql, n, face) + self._normal_flux(qr, n, face))
                - 0.5 * s * (qr - ql))

    def solve_F_HLL(self, ql, qr, n, face=None):
        fl, fr = self._normal_flux(ql, n, face), self._normal_flux(qr, n, face)
        # left / right wave speed estimates
        if hasattr(self.claw, "wave_speeds"):                 # systems: v.n -+ c
            lo_l, hi_l = self.claw.wave_speeds(ql, n)
            lo_r, hi_r = self.claw.wave_speeds(qr, n)
            s1, s2 = np.minimum(lo_l, lo_r), np.maximum(hi_l, hi_r)
        else:
            s1 = np.minimum(self._signed_speed(ql, n, face), self._signed_speed(qr, n, face))
            s2 = np.maximum(self._signed_speed(ql, n, face), self._signed_speed(qr, n, face))
        denom = np.where(s2 - s1 == 0.0, 1.0, s2 - s1)
        star = (s2 * fl - s1 * fr + s1 * s2 * (qr - ql)) / denom
        return np.where(s1 >= 0, fl, np.where(s2 <= 0, fr, star))

    def solve_F_Roe(self, ql, qr, n, face=None):
        raise NotImplementedError("Roe solver not implemented yet")

    def ApplyFluxLimiter(self):
        pass

    # ----------------------------------------------------------------
    # Right-hand side
    # ----------------------------------------------------------------
    def _cell_gradients(self, Q):
        """Green-Gauss cell gradients (n_vars, d, ncells) of Q, using the boundary state q^B on
        boundary faces. Cartesian interior face values use quadratic interpolation
        where three cells are available, otherwise distance-weighted linear interpolation.
        Needed by systems whose viscous flux depends on the full gradient."""
        mesh, claw = self.mesh, self.claw
        G = np.zeros((Q.shape[0], mesh.dim, mesh.ncells))
        for f in range(mesh.nfaces):
            nb = mesh.neighbor_cell[f]
            n = mesh.face_normals[:, f]
            i = nb >= 0
            q_face = 0.5 * (Q + Q[:, np.where(i, nb, np.arange(mesh.ncells))])

            if mesh.is_cartesian or mesh.cartesian_axes:
                cells = np.flatnonzero(i)
                neighbor = nb[cells]
                width = mesh.cell_widths[f % mesh.dim]
                opposite = (f + mesh.dim) % mesh.nfaces

                # Third point: behind this cell, or beyond its neighbor
                # when this cell lies next to a physical boundary.
                third = mesh.neighbor_cell[opposite, cells]
                behind = third >= 0
                third = np.where(
                    behind, third, mesh.neighbor_cell[f, neighbor]
                )

                # Coordinates along the outward normal, relative to this
                # cell's center. Widths also handle periodic wraparound.
                distance = 0.5 * (width[cells] + width[neighbor])
                target = 0.5 * width[cells]
                secant = (Q[:, neighbor] - Q[:, cells]) / distance
                q_face[:, cells] = Q[:, cells] + target * secant

                valid = ((third >= 0) & (third != cells)
                         & (third != neighbor))
                c, j, k = cells[valid], neighbor[valid], third[valid]
                third_position = np.where(
                    behind[valid],
                    -0.5 * (width[c] + width[k]),
                    distance[valid] + 0.5 * (width[j] + width[k]),
                )
                curvature = (
                    (Q[:, k] - Q[:, c]) / third_position - secant[:, valid]
                ) / (third_position - distance[valid])
                q_face[:, c] += (
                    target[valid] * (target[valid] - distance[valid])
                    * curvature
                )

            for label, (name, qb) in self.bc.items():
                m = mesh.boundary_labels[f] == label
                if m.any():
                    q_face = np.where(m, claw.q_boundary(Q, n, name, qb=qb), q_face)
            G += q_face[:, None, :] * n[None] * (mesh.face_areas[f] / mesh.cell_volumes)
        return G

    def solve_F(self, Q):
        mesh, claw = self.mesh, self.claw
        rhs = np.zeros_like(Q)
        
        # full-gradient viscous flux (Navier-Stokes): corrected face gradients from cell gradients
        full_visc = getattr(claw, "full_viscous", False) and claw.mu > 0.0
        G = self._cell_gradients(Q) if full_visc else None
        
        face_values = Reconstruct.reconstruct(
            Q, mesh, p=self.p, slope_method=self.slope_method,
        )

        for f in range(mesh.nfaces):
            nb = mesh.neighbor_cell[f]
            n = mesh.face_normals[:, f]                   # (d, ncells)

            # Everything is evaluated on all cells (so spatially varying claw
            # coefficients like beta(x), nu(x) line up with n), then selected by mask.
            i = nb >= 0
            nb_safe = np.where(i, nb, np.arange(mesh.ncells))

            # Interior trace at this cell's local face.
            qminus = face_values[:, f, :]

            # Neighbor trace at the same physical interface.
            # Boundary entries use this cell and face as safe placeholders;
            # the boundary-flux handling below replaces their fluxes.
            opposing_face = np.where(i, mesh.neighbor_face[f], f)
            qplus = face_values[:, opposing_face, nb_safe]

            face = self._face_coeffs(nb_safe)            # same coefficients on both sides of the face
            flux = self._numerical_flux(qminus, qplus, n, face)           # interior (and periodic) faces

            # Viscous flux  -nu dq/dn, two-point gradient across the face.
            # d = distance between the two cell centers along n (V / A per cell).
            hl = mesh.cell_volumes / mesh.face_areas[f]
            hr = hl[nb_safe]
            nu = self._nu(nb_safe)
            qr = Q[:, nb_safe]                                    # neighbor cell-center state
            if full_visc:
                # g = average of the cell gradients, with the normal component replaced by the
                # two-point difference across the face
                gavg = 0.5 * (G + G[:, :, nb_safe])
                corr = (qr - Q) / (0.5 * (hl + hr)) - np.einsum("mdk,dk->mk", gavg, n)
                g_face = gavg + corr[:, None, :] * n[None]
                fv = claw.flux_visc(0.5 * (Q + qr), g_face)
                flux = flux - np.einsum("mdk,dk->mk", fv, n)
            else:
                flux = flux - nu * (qr - Q) / (0.5 * (hl + hr))

            # boundary faces
            b = ~i
            if b.any():
                flux = np.where(b, self._normal_flux(Q, n, face), flux)     # default: outflow
                for label, (name, qb) in self.bc.items():
                    m = mesh.boundary_labels[f] == label
                    if m.any():
                        # one-sided gradient from the cell center to the boundary face (distance hl/2)
                        q_face = claw.q_boundary(Q, n, name, qb=qb)
                        dq = (q_face - Q) / (0.5 * hl)
                        if full_visc:      # keep the cell's tangential gradient, normal part from q^B
                            g = G + (dq - np.einsum("mdk,dk->mk", G, n))[:, None, :] * n[None]
                        else:
                            g = dq[:, None, :] * n[None]                  # (n_vars, d, ncells)
                        flux = np.where(m, claw.f_boundary(Q, g, n, name, qb=qb, gb=0.0), flux)

            rhs -= flux * mesh.face_areas[f] / mesh.cell_volumes
        return rhs + claw.source(Q, None)


# backwards-compatible name
RiemannSolvers = RiemannSolver
