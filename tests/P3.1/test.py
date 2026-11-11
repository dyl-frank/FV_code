from CLAW import *
from InputHandler import *
from mesh import build_1d_cartesian_mesh

mesh = build_1d_cartesian_mesh( np.linspace( 0.0, 1.0, 100 ) )

dt = 0.01 
ic = lambda x: np.sin( 2.0 * np.pi * x )


claw = LinearAdvectionDiffusion( )
claw.set_initial_condition(ic)


timestepper =TimeStepper(END_TIME, CFL, )

timestepper.run()