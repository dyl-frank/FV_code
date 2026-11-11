from types import SimpleNamespace

from cfdedu_py.util.struct import struct
from src.CLAW import LinearAdvectionDiffusion


def Advection(ndim):
    """Advection conservation law structure.

    pars (rows): S (0), v (1:ndim+1), Ub0 (ndim+1)"""
    return struct(ndim=ndim, nvar=1, npars=ndim + 2, order=1, nbndcnd=1,
                  src=_eval_advec_src_pars,
                  vflux_nrml=_eval_advec_vflux_nrml,
                  inumflux=_eval_advec_inumflux_upwind,
                  bndstvc=_eval_advec_bndstvc,
                  bndflux=_eval_advec_bndflux,
                  estim_max_wave_speed=_eval_advec_maxwave)


def _eval_advec_src_pars(U, pars, X, t):
    return pars[0, :]


def _eval_advec_vflux_nrml(U, dU, pars, X, t, N):
    import numpy as np
    return np.zeros_like(U)


def _eval_advec_inumflux_upwind(UI, UO, pars, X, t, N):
    import numpy as np
    
    # Godunov's REA method (upwind) for linear advection
    ndim = X.shape[0]
    velocity = pars[1:ndim + 1, :]
    vn = np.sum(velocity * N, axis=0)

    return np.where(vn >= 0.0, vn * UI, vn * UO)



def _eval_advec_bndstvc(bndcnd, U, pars, X, t, N):
    pass  # TODO


def _eval_advec_bndflux(bndcnd, U, dU, pars, X, t, N):
    pass  # TODO


def _eval_advec_maxwave(UI, UO, pars, X, t, N):
    import numpy as np
    ndim = X.shape[0]
    v = pars[1:ndim + 1, :]
    vdotN = np.sum(v * N, axis=0)
    return np.abs(vdotN)
