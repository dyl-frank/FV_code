import numpy as np
import CLAW
import RiemannSolvers


class TimeStepper:
    def __init__(self, claw: CLAW, riemann_solver: RiemannSolvers, type = "rk4", cfl = 0.2,):
        self.type = type
        self.cfl = cfl
        self.claw = claw
        self.riemann_solver = riemann_solver

    # need to implement claw update or use a smaller object to hold highly used values
    # def update_values(self):
    #     self.claw.update_values()
    #     self.reimann_solver.update_reimann_solver(self.claw.Q, self.claw.fl, self.claw.fr, self.claw.s1, self.claw.s2)

    # def advance_time_step(self, dt):
        #  rk3(self.claw.Q, dt)
        #  average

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
        return Q + dt * self.riemann_solver.solve_F(Q)

    # RK3
    def rk3(self, dt):
        Q = self.claw.Q
        k1 = self.riemann_solver.solve_F(Q)
        k2 = self.riemann_solver.solve_F((Q + dt / 2 * k1 + dt / 2))
        k3 = self.riemann_solver.solve_F(Q + dt * k2 + dt)
        self.claw.Q = Q + dt / 6 * (k1 + 4 * k2 + k3)


    # Rk4
    def rk4(self, dt):
        Q = self.claw.Q
        k1 = self.riemann_solver.solve_F(Q)
        k2 = self.riemann_solver.solve_F(Q + dt / 2 * k1 + dt / 2)
        k3 = self.riemann_solver.solve_F(Q + dt / 2 * k2 + dt / 2)
        k4 = self.riemann_solver.solve_F(Q + dt * k3 + dt)
        self.claw.Q = Q + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)