import numpy as np

#TODO: Reassign to CLAW

# TODO (not now): Flux limiter
from Reconstruct import reconstruct
from cfdedu_py import claw
import numpy as np


class RiemannSolvers:

    def __init__(self, Q, c, fl, fr, s1, s2):
        self.fl, self.fr = fl, fr
        self.s1, self.s2 = s1, s2
        self.Q = Q

    def update_reimann_solver(self, Q, fl, fr, s1, s2):
        # Call at beginning of each time step with the rest of the updates
        self.fl, self.fr = fl, fr
        self.s1, self.s2 = s1, s2
        self.Q = Q

    def solve_F_HLL(self):
        
        ql = np.roll(self.Q, 1, axis=-1)
        qr = np.roll(self.Q, -1, axis=-1)

        if self.s1 >= 0:
            return self.fl
        elif self.s2 <= 0:
            return self.fr
        else:
            return (self.s2 * self.fl - self.s1 * self.fr + self.s1 * self.s2 * (qr - ql)) / (self.s2 - self.s1)

    def solve_F_ROE(self, Q, grad_Q, CLAW):
        pass



    def ApplyFluxLimiter():
        pass