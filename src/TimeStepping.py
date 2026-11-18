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
        """CFL-limited time step: cfl * min_cell(h / max wave speed)."""
        claw = self.claw
        mesh = claw.mesh
        h = mesh.cell_widths.min(axis=0)                              
        if hasattr(claw, "max_wave_speed"):
            speed = np.max([claw.max_wave_speed(mesh.face_normals[:, f])
                            for f in range(mesh.nfaces)], axis=0)     
        else:
            speed = np.abs(claw.Q).max(axis=0)                        
        dt = self.cfl * float(np.min(h / np.maximum(speed, 1e-14)))
        nu = float(np.max(getattr(claw, "nu", 0.0)))
        return dt

    def run(self,
            T_end: float = 1.0,
            output_format: str = "npz",
            output_dir: Path = Path("./output"),
            output_every: int = 0,
            output_times: list | None = None):

        t, step = 0.0, 0
        times, Qs, Fs = [], [], []
        # requested snapshot times inside (0, T_end], sorted and unique
        pending = sorted({float(tt) for tt in (output_times or []) if 0.0 < tt <= T_end})

        def snapshot():
            self.claw.F = self.riemann_solver.solve_F(self.claw.Q)
            times.append(t)
            Qs.append(self.claw.Q.copy())
            Fs.append(self.claw.F.copy())

        snapshot() # save initial condition

        while t < T_end:
            dt = min(self.compute_minimum_dt(), T_end - t)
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

        self.write_to_output(np.array(times), np.array(Qs), np.array(Fs),
                             output_format, Path(output_dir))
        
        return t

    def write_to_output(self, times, Qs, Fs, output_format="npz", output_dir=Path("./output")):
        # Q, F: (nsnap, n_vars, ncells); times: (nsnap,)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if output_format == "npz":
            mesh = self.claw.mesh
            np.savez(output_dir / "solution.npz", t=times, x=self.claw.cell_centers, Q=Qs, F=Fs,
                     node_coords=mesh.node_coords, cell_nodes=mesh.cell_nodes,
                     element_type=mesh.element_type)
        elif output_format == "npy":
            np.save(output_dir / "t.npy", times)
            np.save(output_dir / "x.npy", self.claw.cell_centers)
            np.save(output_dir / "Q.npy", Qs)
            np.save(output_dir / "F.npy", Fs)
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
