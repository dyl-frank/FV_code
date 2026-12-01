import numpy as np

from src.Reconstruct import reconstruct

'''
Semi-discrete finite volume residual on a Cartesian mesh:

    dQ_i/dt = R(Q)_i = -sum_k (F_{i+1/2,k} - F_{i-1/2,k}) / dx_{i,k} + S(Q_i)

Face i+1/2 in direction k separates cell i (left, interior) from cell i+1 (right);
its normal is the unit vector e_k, pointing from left to right.
'''


def unit_normal(d, k):
    """e_k shaped (d, 1, ..., 1) so it broadcasts against (*N) face arrays."""
    return np.eye(d)[k].reshape((d,) + (1,) * d)


def face_states(Q, k, p=1, bc="periodic"):
    """Left/right states at faces i+1/2 in direction k, each shape (m, *N).

    Entry i holds the face between cell i and cell i+1 (periodic wrap at the end).
    reconstruct returns each cell's values at its own left face (QL) and right face (QR);
    the face i+1/2 thus sees QR of cell i on the left and QL of cell i+1 on the right.
    """
    if bc != "periodic":
        raise NotImplementedError(f"boundary treatment '{bc}' not implemented yet (only 'periodic')")
    Q_at_left_face, Q_at_right_face = reconstruct(Q, p)
    axis = 1 + k  # axis 0 is the component axis
    return Q_at_right_face, np.roll(Q_at_left_face, -1, axis=axis)


def residual(claw, riemann, Q, p=1, bc="periodic"):
    """R(Q), shape (m, *N)."""
    mesh = claw.mesh
    R = np.zeros_like(Q)
    for k in range(claw.d):
        uL, uR = face_states(Q, k, p, bc)
        F = riemann.solve_F(uL, uR, unit_normal(claw.d, k))   # F[i] = F_{i+1/2}
        axis = 1 + k
        dF = F - np.roll(F, 1, axis=axis)                       # F_{i+1/2} - F_{i-1/2}
        R -= dF / mesh.dx_broadcast(k)[None]

    # Cell-centered source (zero for the scalar laws); gradient not needed for inviscid problems
    R += claw.source(Q, None)
    return R
