function sgndist = create_sgndist_curve_diff(xy_outer, varargin)
%CREATE_SGNDIST_CURVE_DIFF Create signed distance function from numeric
%curves

% Create signed distance function and refinement
fd = @(p) eval_sgndist_curve_diff(p, xy_outer, varargin);

% Create parameters structure
pars = struct('xy_outer', xy_outer, 'xy_inner', varargin);

% Create signed distance function structure
sgndist = struct('fd', fd, 'pars', pars);

end

function d = eval_sgndist_curve_diff(p, xy_outer, xy_int)
%EVAL_SGNDIST_CURVE_DIFF Evaluate signed distance function from numeric
%curves

% Signed distance function for outer curve
d = dpoly(p, xy_outer');

% Use dpoly and return if no interior curves to cut away
if isempty(xy_int), return; end

% Create signed distance function by cutting away interior curves
for k = 1:numel(xy_int)
    d = ddiff(d, dpoly(p, xy_int{k}'));
end

end