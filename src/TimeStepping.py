import numpy as np
import CLAW
import RiemannSolvers


class TimeStepper:
    def __init__(self, claw: CLAW, riemann_solver: RiemannSolvers.RiemannSolvers, type = "rk4", cfl = 0.2,):
        self.type = type
        self.cfl = cfl
        self.claw = claw
        self.riemann_solver = riemann_solver

    def advance_time_step(self, dt):
        getattr(self, self.type)(dt)
        self.rk3(dt)


    # def compute_minimum_dt(self, wave speed... )
    # def run(T_end):
        # for t < T_end:
            # advance_timestep()
            # write_to_output()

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