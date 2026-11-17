import numpy as np

# TODO (not now): Flux limiter / higher-order reconstruction


class RiemannSolver:
    """First-order finite-volume right-hand side for a CLAW on a mesh.Mesh.

    solve_F(Q) returns dQ/dt = -(1/V) sum_faces A_f F_n, shape (n_vars, ncells),
    where F_n is the Rusanov (local Lax-Friedrichs) inviscid numerical flux.
    The viscous flux is not included yet.

    bc : optional dict {boundary label: (bc name, qb)} using the claw's
        f_boundary (e.g. {1: ("dbc", 0.0), 2: ("char", 0.0)}). Boundary faces
        whose label is not listed use simple outflow (the interior flux).
    """

    def __init__(self, claw, bc: dict | None = None):
        self.claw = claw
        self.mesh = claw.mesh
        self.bc = bc or {}

    def _normal_flux(self, u, n):
        """f_invisc(u) . n, shape (n_vars, k)."""
        return np.einsum("mdk,dk->mk", self.claw.flux_invisc(u), n)

    def _wave_speed(self, u, n):
        if hasattr(self.claw, "max_wave_speed"):
            return np.broadcast_to(self.claw.max_wave_speed(n), u.shape[-1:])
        return np.abs(u).max(axis=0)                      # e.g. Burgers: |u|

    def solve_F(self, Q):
        mesh, claw = self.mesh, self.claw
        rhs = np.zeros_like(Q)
        for f in range(mesh.nfaces):
            nb = mesh.neighbor_cell[f]
            n = mesh.face_normals[:, f]                   # (d, ncells)
            flux = np.empty_like(Q)

            # interior (and periodic) faces: Rusanov flux
            i = nb >= 0
            uL, uR, ni = Q[:, i], Q[:, nb[i]], n[:, i]
            s = np.maximum(self._wave_speed(uL, ni), self._wave_speed(uR, ni))
            flux[:, i] = 0.5 * (self._normal_flux(uL, ni) + self._normal_flux(uR, ni)) - 0.5 * s * (uR - uL)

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
