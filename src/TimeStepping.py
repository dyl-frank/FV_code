import numpy as np
from OutputHandler import *

class TimeStepper:
    def __init__(self, 
                 claw,
                 riemann_solver, 
                 type = "rk4", 
                 cfl = 0.4):
        
        self.type = type.lower()
        self.cfl = cfl
        self.claw = claw
        self.riemann_solver = riemann_solver

        schemes = {
            "rk1": self.explicit_euler,
            "explicit_euler": self.explicit_euler,
            "rk3": self.rk3,
            "rk4": self.rk4,
        }
        if self.type not in schemes:
            raise ValueError(f"Unknown time stepper '{type}'. Choose from {sorted(schemes)}")
        self._step = schemes[self.type]

    def compute_minimum_dt(self):
        """CFL-limited time step, eq. (73) of the project:

            dt = cfl / max_cells sum_k ( S_k / dx_k + 2 nu / dx_k^2 )

        S_k is the fastest wave speed in direction k (max over the cell's two faces normal
        to k on hcube cells; max over all faces on simplices, whose cell_widths are the
        inradius-type length 2|K|/|dK| in every direction). nu is the diffusion coefficient
        (nu_eff = nu for advection-diffusion and Burgers').
        """
        claw = self.claw
        mesh = claw.mesh
        widths = mesh.cell_widths                                       # (d, ncells)
        if hasattr(claw, "max_wave_speed"):
            speeds = np.array([np.broadcast_to(claw.max_wave_speed(mesh.face_normals[:, f], claw.Q),
                                               (mesh.ncells,)) for f in range(mesh.nfaces)])
        else:                                                           # e.g. Burgers: |u|
            speeds = np.tile(np.abs(claw.Q).max(axis=0), (mesh.nfaces, 1))
        if mesh.element_type == "hcube":
            d = mesh.dim
            S = np.maximum(speeds[:d], speeds[d:])                      # (d, ncells), faces k and k + d
        else:
            S = np.tile(speeds.max(axis=0), (mesh.dim, 1))
        nu = np.asarray(getattr(claw, "nu", 0.0), dtype=float)
        rate = np.sum(S / widths + 2.0 * nu / widths ** 2, axis=0)
        return self.cfl / max(float(np.max(rate)), 1e-14)

    def run(self,
            T_end: float = 1.0,
            output_format: str = "npz",
            output_dir: Path = Path("./output"),
            output_every: int = 0,
            output_times: list | None = None,
            checkpoint: bool = False):

        # Optional on-disk history after every dump, for runs that may fail.
        # Rewriting the history adds I/O, so other cases retain final-only writes.

        t, step = 0.0, 0
        times, Qs, Fs, steps = [], [], [], []
        # requested snapshot times inside (0, T_end], sorted and unique
        pending = sorted({float(tt) for tt in (output_times or []) if 0.0 < tt <= T_end})

        def snapshot():
            self.claw.F = self.riemann_solver.solve_F(self.claw.Q)
            times.append(t)
            steps.append(step)
            Qs.append(self.claw.Q.copy())
            Fs.append(self.claw.F.copy())
            if checkpoint:
                self.write_to_output(np.array(times), np.array(Qs), np.array(Fs),
                                     output_format, Path(output_dir), steps=np.array(steps))

        snapshot() # save initial condition

        while t < T_end:
            dt_cfl = self.compute_minimum_dt()
            if not (np.isfinite(dt_cfl) and dt_cfl > 1e-12 * T_end):   # wave speeds blew up: stop, do not crawl
                raise FloatingPointError(f"time step collapsed (dt = {dt_cfl}) at t = {t:.6g}, step {step}: "
                                         "the solution has blown up")
            dt = min(dt_cfl, T_end - t)
            hit = bool(pending) and pending[0] - t <= dt       # land exactly on the next requested time
            if hit:
                dt = pending[0] - t
            self.advance_time_step(dt)
            step += 1

            # Output cases
            if hit:
                t = pending.pop(0)
            elif dt >= T_end - t:
                t = T_end
            else:
                t += dt

            if hit or (output_every > 0 and step % output_every == 0 and t < T_end):
                snapshot()
                print(f"Dumped output at t = {t:.4e}, step {step},  with dt = {dt:.4e}")

        if times[-1] != t:                                     # final state, unless just saved
            snapshot()

        if not checkpoint:
            self.write_to_output(np.array(times), np.array(Qs), np.array(Fs),
                                 output_format, Path(output_dir), steps=np.array(steps))
        
        return t

    def write_to_output(self, times, Qs, Fs, output_format="npz", output_dir=Path("./output"), steps=None):
        # Q, F: (nsnap, n_vars, ncells); times: (nsnap,)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        claw = self.claw
        mesh = claw.mesh

        # Labeled fields from the claw (e.g. H, eta, h, v for shallow water), stacked over
        # snapshots: scalars (nsnap, ncells), vectors (nsnap, d, ncells). Saved as "f_<name>".
        fields = {}
        for Q, F in zip(Qs, Fs):
            for name, arr in claw.output_fields(Q, F).items():
                fields.setdefault(name, []).append(np.array(arr, dtype=float))
        labeled = {f"f_{name}": np.array(vals) for name, vals in fields.items()}
        labeled["field_names"] = np.array(list(fields))
        if steps is not None:
            labeled["steps"] = np.asarray(steps, dtype=int)

        if output_format == "npz":
            # Replace only a complete archive so readers can use the previous
            # checkpoint while the next is being written.
            temporary = output_dir / "solution.tmp.npz"
            np.savez(temporary, t=times, x=claw.cell_centers, Q=Qs, F=Fs,
                     node_coords=mesh.node_coords, cell_nodes=mesh.cell_nodes,
                     element_type=mesh.element_type, **labeled)
            temporary.replace(output_dir / "solution.npz")
        elif output_format == "npy":
            np.save(output_dir / "t.npy", times)
            np.save(output_dir / "x.npy", claw.cell_centers)
            np.save(output_dir / "Q.npy", Qs)
            np.save(output_dir / "F.npy", Fs)
            for key, arr in labeled.items():
                np.save(output_dir / f"{key}.npy", arr)
        else:
            raise ValueError(f"Unknown output format '{output_format}' (use 'npz' or 'npy')")

    def advance_time_step(self, dt):
        self._step(dt)

    # Explicit Euler (RK1)
    def explicit_euler(self, dt):
        Q = self.claw.Q
        self.claw.Q = Q + dt * self.riemann_solver.solve_F(Q)

    # RK3 
    def rk3(self, dt):
        Q = self.claw.Q
        F = self.riemann_solver.solve_F
        k1 = F(Q)
        k2 = F(Q + dt / 2 * k1)
        k3 = F(Q - dt * k1 + 2 * dt * k2)
        self.claw.Q = Q + dt / 6 * (k1 + 4 * k2 + k3)

    # RK4
    def rk4(self, dt):
        Q = self.claw.Q
        F = self.riemann_solver.solve_F
        k1 = F(Q)
        k2 = F(Q + dt / 2 * k1)
        k3 = F(Q + dt / 2 * k2)
        k4 = F(Q + dt * k3)
        self.claw.Q = Q + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
