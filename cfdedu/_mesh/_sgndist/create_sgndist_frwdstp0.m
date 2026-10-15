function sgndist = create_sgndist_frwdstp0(cfg)
%CREATE_SGNDIST_FRWDSTP0 Signed distance function of forward step

% Define geometry configuration
if cfg == 0
    x1 = 0; x2 = 0.6; x3 = 3;
    y1 = 0; y2 = 0.2; y3 = 1;
end

% Create signed distance function and refinement
fd = @(p) ddiff(drectangle(p, 0, 3, 0, 1), drectangle(p, 0.6, 3, 0, 0.2));

% Create parameters structure
pars = struct('x1', x1, 'x2', x2, 'x3', x3, 'y1', y1, 'y2', y2, 'y3', y3);

% Create signed distance function structure
sgndist = struct('fd', fd, 'pars', pars);

end