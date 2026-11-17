import numpy as np
import CLAW
import RiemannSolvers


class TimeStepper:

    # def compute_minimum_dt(self, wave speed... )
    # def run(T_end):
        # for t < T_end:

            # advance_timestep()
            # update_values()
            # write_to_output()   # Only at end of the simulation, faster to write to an array and split later for paraview

        # compute minimum timestep

    

    # Explicit Euler
    def explicit_euler(self, dt):
        Q = self.claw.Q
        self.claw.Q = Q + dt * self.riemann_solver.rhs(Q)

    # RK3
    def rk3(self, dt):
        Q = self.claw.Q
        k1 = self.riemann_solver.rhs(Q)
        k2 = self.riemann_solver.rhs((Q + dt / 2 * k1))
        k3 = self.riemann_solver.rhs(Q - dt * k1 + 2 * dt * k2)
        self.claw.Q = Q + dt / 6 * (k1 + 4 * k2 + k3)


    # Rk4
    def rk4(self, dt):
        Q = self.claw.Q
        k1 = self.riemann_solver.rhs(Q)
        k2 = self.riemann_solver.rhs(Q + dt / 2 * k1 )
        k3 = self.riemann_solver.rhs(Q + dt / 2 * k2 )
        k4 = self.riemann_solver.rhs(Q + dt * k3 )
        self.claw.Q = Q + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)