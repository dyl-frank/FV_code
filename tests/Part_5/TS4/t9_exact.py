"""Cole-Hopf exact solution for the periodic viscous Burgers T9 problem.

q_t + q q_x = nu q_xx, q(x,0) = m + a sin(2 pi x), m=0.2, a=1/pi.
In the moving coordinate z=x-mt, q=m-2nu*d_z(log(phi)), where phi solves
phi_t=nu*phi_zz with phi(z,0)=exp(A cos(2pi z)), A=a/(4pi nu).
Differentiating the heat-kernel convolution and integrating by parts gives

    q = m + a * integral sin(2pi(z+s)) exp(E) ds / integral exp(E) ds,
    E = A cos(2pi(z+s)) - s**2/(4nu t),  integrals over the real line.

The positive integrals avoid cancellation in a Fourier-series evaluation at
small nu. Evaluate with midpoint quadrature, subtracting the largest exponent
at each x to prevent underflow/overflow. Truncate at a*t+12*sqrt(2nu*t), beyond
all possible stationary points (|s| <= a*t) plus twelve heat-kernel deviations.
The default quadrature is checked to converge for the TS4 viscosities at T=1.

Cole-Hopf/heat-kernel derivation: E. Tabak, The Burgers Equation, section 6.3:
https://math.nyu.edu/~tabak/PDEs/The_Burgers-Equation.pdf
"""
import numpy as np

MEAN = 0.2
AMPLITUDE = 1.0 / np.pi


def exact(t, x, nu, n_quad=2048):
    """Evaluate the analytic T9 solution by stable positive quadrature."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(t) or t < 0 or not np.isfinite(nu) or nu <= 0:
        raise ValueError("T9 exact solution requires finite t >= 0 and nu > 0")
    if not np.isfinite(x).all():
        raise ValueError("T9 exact coordinates must be finite")
    if not isinstance(n_quad, int) or n_quad < 2:
        raise ValueError("n_quad must be an integer >= 2")
    if t == 0:
        return MEAN + AMPLITUDE * np.sin(2.0 * np.pi * x)
    radius = AMPLITUDE * t + 12.0 * np.sqrt(2.0 * nu * t)
    offsets = ((np.arange(n_quad) + 0.5) / n_quad * 2.0 - 1.0) * radius
    gaussian = -offsets**2 / (4.0 * nu * t)
    amplitude = AMPLITUDE / (4.0 * np.pi * nu)
    z = (x.ravel() - MEAN * t) % 1.0
    result = np.empty(z.size)
    for start in range(0, z.size, 128):
        phase = 2.0 * np.pi * (z[start:start + 128, None] + offsets)
        exponent = amplitude * np.cos(phase) + gaussian
        weights = np.exp(exponent - exponent.max(axis=1, keepdims=True))
        result[start:start + 128] = MEAN + AMPLITUDE * (
            (np.sin(phase) * weights).sum(axis=1) / weights.sum(axis=1))
    return result.reshape(x.shape)
