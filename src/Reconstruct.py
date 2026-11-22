import numpy as np

'''
The purpose of this file is to reconstruct face values from cell-centered values.
Reconstruction is done using a polynomial of degree p, which is determined by the user. 
This reconstruction is then fed to the numerical flux function to compute fluxes across cell faces.
'''

def reconstruct(Q,dx,p):
##################################################################################
# \param[in] Q: cell-centered values of the conserved variables, shape (n_vars, *N)
# \param[in] dx: cell widths
# \param[in] p: degree of the polynomial used for reconstruction
# \param[out] QL: left face values of the conserved variables, shape (n_vars, *N)
# \param[out] QR: right face values of the conserved variables, shape (n_vars, *N)
##################################################################################

    # first-order reconstruction (p=1) is just piecewise constant, so we return cell-centered values
    if p == 1:
        QL = Q
        QR = Q

        return [QL, QR]

    if p == 2:
        sigma = minmod(Q, dx)
        QR = Q + (dx/2) * sigma
        QL = Q - (dx/2) * sigma

        return [QL, QR]

    else:
        raise NotImplementedError("Reconstruction of order p > 2 is not implemented yet.")

def minmod(Q, dx):
##################################################################################
# \param[in] Q: cell-centered values of the conserved variables, shape (n_vars, *N)
# \param[in] dx: cell widths
# \param[out] sigma: slope of reconstruction polynomial, shape (n_vars, *N)
##################################################################################
    dx = np.broadcast_to(np.asarray(dx, dtype=float), (Q.shape[1],))
    ql = np.roll(Q, 1, axis=1) # left neighbor
    qr = np.roll(Q, -1, axis=1) # right neighbor

    a = (Q - ql) / dx
    b = (qr - Q) / dx
    return np.where(
        (a * b) > 0,
        np.sign(a) * np.minimum(np.abs(a), np.abs(b)),
        0.0,
    )
