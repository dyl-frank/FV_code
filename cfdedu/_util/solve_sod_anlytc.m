function [rho, Sh, St, vs, Sr] = solve_sod_anlytc(x, T)
%SOLVE_SOD_ANLYTC Compute analytical solution to Sod's shock tube at
%points x and time T.
%
%Input arguments
%---------------
% xc : Array (nx,) : Spatial evaluation points
%
% T : Number : Time instance of interest
%
%Output arguments
%----------------
% rho : Array (nx,) : Density at (xc(k), T)
%
% Sh, St : Number : Head/tail of rarefaction
%
% vs, Sr : Number : Velocity in "star" region, shock speed

% Preallocate
xt = (x-0.5)/T;
rho = zeros(1, numel(xt));

% Define left/right states
gamma = 1.4;
rl = 1; vl = 0; pl = 1;
rr = 0.125; vr = 0; pr = 0.1;
cl = sqrt(gamma*pl/rl);
cr = sqrt(gamma*pr/rr);

% Define "star" states; usually comes from iterative method; tabulated here
vs = 0.92745;
ps = 0.30313;

% Left rarefaction
rsl = rl*(ps/pl)^(1/gamma);
cs = sqrt(gamma*ps/rsl);
Sh = vl-cl;
St = vs-cs;

% Right shock
rsr = rr*(ps/pr+(gamma-1)/(gamma+1))/((gamma-1)/(gamma+1)*ps/pr+1);
Sr = vr+cr*sqrt((gamma+1)*ps/2/gamma/pr+(gamma-1)/2/gamma);

% left side of contact
idx0 = xt<=Sh;
idx1 = xt>Sh&xt<=St;
idx2 = xt>St&xt<=vs;

rho(idx0) = rl;
rho(idx1) = rl*(2/(gamma+1)+(gamma-1)/(gamma+1)/cl*(vl-xt(idx1))).^(2/(gamma-1));
rho(idx2) = rsl;

% right side of contact
idx0 = xt>vs&xt<=Sr;
idx1 = xt>Sr;

rho(idx0) = rsr;
rho(idx1) = rr;

end