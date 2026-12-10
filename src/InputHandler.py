from dataclasses import dataclass


@dataclass
class Input:
    """Run parameters shared by the solver components.

    n_vars     : number of conservative variables m
    T          : final time
    cfl        : CFL number used to choose dt (eq. 73)
    integrator : "euler", "rk3" (SSP-RK3), or "rk4"
    p          : reconstruction order passed to Reconstruct.reconstruct (1 = piecewise constant)
    bc         : boundary treatment; only "periodic" is implemented so far
    """
    n_vars: int = 1
    T: float = 1.0
    cfl: float = 0.5
    integrator: str = "rk3"
    p: int = 1
    bc: str = "periodic"
