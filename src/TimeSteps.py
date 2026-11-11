import numpy as np


# Explicit Euler
def explicit_euler(Q, dt, t, F):
    return Q + dt * F(Q, t)

# RK3
def rk3(Q, dt, t, F):
    k1 = F(Q, t)
    k2 = F(Q + dt / 2 * k1, t + dt / 2)
    k3 = F(Q + dt * k2, t + dt)
    return Q + dt / 6 * (k1 + 4 * k2 + k3)


# Rk4
def rk4(Q, dt, t, F):
    k1 = F(Q, t)
    k2 = F(Q + dt / 2 * k1, t + dt / 2)
    k3 = F(Q + dt / 2 * k2, t + dt / 2)
    k4 = F(Q + dt * k3, t + dt)
    return Q + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)