function [x, rho] = solve_sod_anlytc_forplt(N, T)
%SOLVE_SOD_ANLYTC_FORPLT Compute analytical solution to Sod's shock tube at
%time T, evaluate N points in rarefaction

% Compute analytical solution to Sod
[~, Sh, St, vs, Sr] = solve_sod_anlytc(0.5, T);

% Setup critial points
xl = 0;
xh = 0.5+Sh*T;
xt = 0.5+St*T;
xrar = linspace(xh, xt, N);
xs1 = 0.5+vs*T;
xs2 = 0.5+Sr*T;
xr = 1;

% Define evaluation points and solution at critical points
x{1} = [xl, xh]; rho{1} = solve_sod_anlytc([xl, xh-1e-6], T);
x{2} = xrar; rho{2} = solve_sod_anlytc(xrar, T);
x{3} = [xt, xs1]; rho{3} = solve_sod_anlytc([xt+1e-6, xs1-1e-6], T);
x{4} = [xs1, xs2]; rho{4} = solve_sod_anlytc([xs1+1e-6, xs2-1e-6], T);
x{5} = [xs2, xr]; rho{5} = solve_sod_anlytc([xs2+1e-6, xr-1e-6], T);

end