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
# \param[in] slope_method: "minmod" (default), "superbee", or "unlim_MUSCL"
# \param[out] QL: left face values of the conserved variables, shape (n_vars, *N)
# \param[out] QR: right face values of the conserved variables, shape (n_vars, *N)
##################################################################################
    Q = np.asarray(Q)

    shape = (Q.shape[0], mesh.nfaces, mesh.ncells)
   
    # first-order reconstruction (p=1) is just piecewise constant, so we return cell-centered values
    if p == 1:
        return np.broadcast_to(Q[:, None, :], shape).copy() # for 1D, return left and right face values

    if slope_method not in ["minmod", "superbee", "unlim_MUSCL"]:
        raise ValueError(f"Unknown slope method: {slope_method}")

    if p == 2:
        if mesh.is_cartesian or mesh.cartesian_axes:
            return cartesian_faces(Q, mesh, slope_method)
        raise NotImplementedError(
            "Second-order reconstruction requires a Cartesian mesh; "
            "use p=1 for unstructured meshes."
        )

    else:
        raise NotImplementedError("Reconstruction of order p > 2 is not implemented yet.")
        
    

def cartesian_faces(Q, mesh, slope_method="minmod"):
    """Directional Cartesian slopes using connectivity, including cutout walls.

    Missing neighbors use the cell value (constant extrapolation). Minmod
    and Superbee therefore give zero slope normal to a boundary. Periodic
    connections are taken directly from the mesh.
    """
    faces = np.broadcast_to(
        Q[:, None, :], (Q.shape[0], mesh.nfaces, mesh.ncells)
    ).astype(np.result_type(Q.dtype, np.float64), copy=True)
    cells = np.arange(mesh.ncells)
    for axis in range(mesh.dim):
        minus, plus = axis, axis + mesh.dim
        left = mesh.neighbor_cell[minus]
        right = mesh.neighbor_cell[plus]
        left = np.where(left >= 0, left, cells)
        right = np.where(right >= 0, right, cells)
        width = mesh.cell_widths[axis]
        dl = 0.5 * (width + width[left])
        dr = 0.5 * (width + width[right])
        a = (Q - Q[:, left]) / dl
        b = (Q[:, right] - Q) / dr
        if slope_method == "minmod":
            slope = np.where(a * b > 0,
                             np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)
        elif slope_method == "superbee":
            # sigma = phi(a / b) * b, evaluated without division so b=0 is safe.
            # phi(r) = max(0, min(1, 2*r), min(2, r)).
            slope = np.where(
                a * b > 0,
                np.sign(a) * np.maximum(
                    np.minimum(2.0 * np.abs(a), np.abs(b)),
                    np.minimum(np.abs(a), 2.0 * np.abs(b)),
                ),
                0.0,
            )
        else:
            slope = (Q[:, right] - Q[:, left]) / (dl + dr)
        faces[:, minus] -= 0.5 * width * slope
        faces[:, plus] += 0.5 * width * slope
    return faces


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


def unlim_MUSCL_slope(Q, widths, axis):
    """Unlimited MUSCL slopes using periodic neighbors along a grid axis."""
    spatial_axis = axis - 1
    d_minus = 0.5 * (widths + np.roll(widths, 1, axis=spatial_axis))
    d_plus = 0.5 * (widths + np.roll(widths, -1, axis=spatial_axis))
    return (np.roll(Q, -1, axis=axis) - np.roll(Q, 1, axis=axis)) / (d_minus + d_plus)
