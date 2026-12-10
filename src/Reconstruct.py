import numpy as np

'''
The purpose of this file is to reconstruct face values from cell-centered values.
Reconstruction is done using a polynomial of degree p, which is determined by the user. 
This reconstruction is then fed to the numerical flux function to compute fluxes across cell faces.
'''

def reconstruct(Q, mesh, p, slope_method="minmod"):
##################################################################################
# \param[in] Q: cell-centered values of the conserved variables, shape (n_vars, *N)
# \param[in] mesh: mesh object containing cell widths and heights
# \param[in] p: degree of the polynomial used for reconstruction
# \param[out] QL: left face values of the conserved variables, shape (n_vars, *N)
# \param[out] QR: right face values of the conserved variables, shape (n_vars, *N)
##################################################################################
    Q = np.asarray(Q)
   
    # first-order reconstruction (p=1) is just piecewise constant, so we return cell-centered values
    if p == 1:
        if mesh.dim == 1:
            return Q, Q # for 1D, return left and right face values
        return Q, Q, Q, Q # for 2D, return left, right, bottom, top face values

    if p == 2:
        q_grid = mesh.to_grid(Q)

        if slope_method == "minmod":
            slope = minmod
        elif slope_method == "centered":
            slope = centered_slope
        else:
            raise ValueError(f"Unknown slope method: {slope_method}")

        dx = mesh.to_grid(mesh.cell_widths[0])
        sigmax = slope(q_grid, dx, axis=1)

        QR = q_grid + (dx/2) * sigmax
        QL = q_grid - (dx/2) * sigmax

        if mesh.dim == 1:
            return mesh.from_grid(QL), mesh.from_grid(QR) # for 1D, return left and right face values
        
        dy = mesh.to_grid(mesh.cell_widths[1])
        sigmay = slope(q_grid, dy, axis=2)

        Qtop = q_grid + (dy/2) * sigmay
        Qbottom = q_grid - (dy/2) * sigmay

        return mesh.from_grid(QL), mesh.from_grid(QR), mesh.from_grid(Qbottom), mesh.from_grid(Qtop) # for 2D, return left, right, bottom, top face values

    else:
        raise NotImplementedError("Reconstruction of order p > 2 is not implemented yet.")
        
    

def minmod(Q, widths, axis):
##################################################################################
# \param[in] Q: cell-centered values of the conserved variables, shape (n_vars, *N)
# \param[in] widths: cell widths
# \param[out] sigma: slope of reconstruction polynomial, shape (n_vars, *N)
##################################################################################
    spatial_axis = axis - 1
    q_minus = np.roll(Q, 1, axis=axis) # left/bottom neighbor
    q_plus = np.roll(Q, -1, axis=axis) # right/top neighbor

    d_minus = 0.5 * (widths + np.roll(widths, 1, axis=spatial_axis))
    d_plus = 0.5 * (widths + np.roll(widths, -1, axis=spatial_axis))

    a = (Q - q_minus) / d_minus
    b = (q_plus - Q) / d_plus

    return np.where(
        (a * b) > 0,
        np.sign(a) * np.minimum(np.abs(a), np.abs(b)),
        0.0,
    )


def centered_slope(Q, widths, axis):
    """Unlimited centered slopes using periodic neighbors along a grid axis."""
    spatial_axis = axis - 1
    d_minus = 0.5 * (widths + np.roll(widths, 1, axis=spatial_axis))
    d_plus = 0.5 * (widths + np.roll(widths, -1, axis=spatial_axis))
    return (np.roll(Q, -1, axis=axis) - np.roll(Q, 1, axis=axis)) / (d_minus + d_plus)
