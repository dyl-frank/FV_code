from cfdedu_py.util.struct import struct
from src.CLAW import LinearAdvectionDiffusion
from inspect import signature
from typing import Callable

import numpy as np

'''
The purpose of this file is to reconstruct face values from cell-centered values.
Reconstruction is done using a polynomial of degree p, which is determined by the user. 
This reconstruction is then fed to the numerical flux function to compute fluxes across cell faces.
'''

def reconstruct(Q,p):
##################################################################################
# \param[in] Q: cell-centered values of the conserved variables, shape (n_vars, *N)
# \param[in] p: degree of the polynomial used for reconstruction
# \param[out] QL: left face values of the conserved variables, shape (n_vars, *N)
# \param[out] QR: right face values of the conserved variables, shape (n_vars, *N)
##################################################################################

    # first-order reconstruction (p=1) is just piecewise constant, so we return cell-centered values
    if p == 1:
        QL = Q
        QR = Q

        return [QL, QR]

    else:
        raise NotImplementedError("Reconstruction of order p > 1 is not implemented yet.")




