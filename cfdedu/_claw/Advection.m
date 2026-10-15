function claw = Advection(ndim)
%Advection

% Create conservation law structure
% pars: S (1), v (2:ndim+1), Ub0 (ndim+2)
claw = struct('ndim', ndim, 'nvar', 1, 'npars', ndim+2,...
              'order', 1, 'nbndcnd', 1,...
              'src', @eval_advec_src_pars, ...
              'vflux_nrml', @eval_advec_vflux_nrml, ...
              'inumflux', @eval_advec_inumflux_upwind, ...
              'bndstvc', @eval_advec_bndstvc, ...
              'bndflux', @eval_advec_bndflux, ...
              'estim_max_wave_speed', @eval_advec_maxwave);

end

function S = eval_advec_src_pars(U, pars, X, t)
S = pars(1,:);
end

function Fv = eval_advec_vflux_nrml(U, dU, pars, X, t, N)
Fv = zeros(size(U));
end

function Fs = eval_advec_inumflux_upwind(UI, UO, pars, X, t, N)
%TODO
end

function Ub = eval_advec_bndstvc(bndcnd, U, pars, X, t, N)
%TODO
end

function Fb = eval_advec_bndflux(bndcnd, U, dU, pars, X, t, N)
%TODO
end

function Smax = eval_advec_maxwave(UI, UO, pars, X, t, N)
ndim=size(X,1);
v = pars(2:ndim+1,:);
vdotN = sum(v.*N,1);
Smax = abs(vdotN);
end