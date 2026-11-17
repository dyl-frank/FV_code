from CLAW import *
from RiemannSolvers import RiemannSolvers
from TimeStepping import TimeStepper
from types import SimpleNamespace
from mesh import build_1d_cartesian_mesh
import matplotlib.pyplot as plt

"""1D Linear Advection, Constant Velocity, Sine Wave"""


mesh = build_1d_cartesian_mesh( np.linspace( 0.0, 1.0, 100 ) )

dt = 0.01 
T = 1.0
beta = 1.0 # wave speed
inp = SimpleNamespace(n_vars=1)

# create equation object
claw = LinearAdvectionDiffusion(
    inp=inp,
    mesh=mesh,
    beta=np.array([beta]),
    nu=0.0, # inviscid
)

# initial condition
def ic(x):
    return np.sin(2.0 * np.pi * x)[None, :]

claw.set_initial_condition(ic)
initial_Q = claw.Q.copy()

# send to spatial solver
riemann_solver = RiemannSolvers(claw)

timestepper = TimeStepper(claw=claw, riemann_solver=riemann_solver, type="rk4", )

print("CFL = ", abs(beta) * dt / np.min(claw.dV))

t = 0.0
while t < T:
    next_t = min(t + dt, T)
    timestepper.advance_time_step(next_t - t)
    t = next_t

final_Q = claw.Q.copy()

x = claw.xc[0]
exact_Q = np.sin(2.0 * np.pi * (x - beta * t))[None, :]
error = final_Q - exact_Q

plt.figure(1)
plt.plot(x, initial_Q[0], label="Initial Condition")
plt.plot(x, final_Q[0], label="Final Condition")
plt.plot(x, exact_Q[0], label="Exact Solution")
plt.xlabel("x")
plt.ylabel("Q")
plt.legend()
plt.show()