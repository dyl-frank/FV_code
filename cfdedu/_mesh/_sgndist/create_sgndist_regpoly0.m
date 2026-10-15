function sgndist = create_sgndist_regpoly0(cfg)
%CREATE_SGNDIST_REGPOLY0 Signed distance function of regular polygon

% Define geometry configuration
npt = cfg+3;
th = linspace(0, 2*pi, npt+1)+pi/2;
xy = [cos(th); sin(th)];

% Create signed distance function and refinement
fd = @(p) dpoly(p, xy');

% Create parameters structure
pars = struct('r', 1, 'xy', xy);

% Create signed distance function structure
sgndist = struct('fd', fd, 'pars', pars);

end