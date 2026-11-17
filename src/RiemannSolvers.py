#TODO: HLL, Solve numerical flux for given mesh and Q values / grad Q values. Reassign to CLAW

# TODO (not now): Flux limiter
from Reconstruct import reconstruct
from cfdedu_py import claw
import numpy as np


class RiemannSolvers:
    def __init__(self, claw):
        self.claw = claw
        beta = np.asarray(claw.beta, dtype=float)
        self.a = float(beta[0])  # Assuming beta is a 1D array with the velocity in the x-direction

    def hll_flux(self, QL, QR):
        fL = self.claw.flux_invisc(QL)[:, 0, :]
        fR = self.claw.flux_invisc(QR)[:, 0, :]

        sL = min(0.0, self.a)
        sR = max(0.0, self.a)

        if sL >= 0:
            return fL
        elif sR <= 0:
            return fR
        else:
            return (fL*sR - fR*sL + sL*sR*(QR-QL)) / (sR - sL)
        
    def rhs(self, Q):
        # Reconstuct face values from cell-centered values
        qleft, qright = reconstruct(Q, p=1)  # p=1 for first-order reconstruction
        # For periodic bcs, face 0 and face N are the same interface
        QL = np.concatenate((qright[:, -1:], qright), axis=1)
        QR = np.concatenate((qleft, qleft[:, :1]), axis=1)

        # Compute numerical fluxes at faces
        F = self.hll_flux(QL, QR)
        # Compute divergence of fluxes and return as rhs
        dx = np.asarray(self.claw.dV, dtype=float)
        dF = -(F[:,1:] - F[:,:-1]) / dx
        return dF

def ApplyFluxLimiter():
    pass