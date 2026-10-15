function msh = generate_umesh2d_nacasym0(cfg, nref)
%GENERATE_UMESH2D_NACASYM0 Generate mesh of NACA0012 airfoil
%
%Input arguments
%---------------
% CFG : Number : Configuration number
%
% NREF : Number : Refinement level
%
%Output arguments
%----------------
% MSH : See notation.m

% Create signed distance function
sgndist = create_sgndist_nacasym0(cfg);
sgndist_info = {'create_sgndist_nacasym0', cfg};
circx = sgndist.pars.circx;
circr = sgndist.pars.circr;
fix = [0, 0; 1, 0; circx-circr, 0; circx+circr, 0];

% Create refinement function
hlead=0.008; htrail=0.03; hmax=5;
% x1 = 0; x2 = 1; y1 = 0; y2 = 1.25;
% fh = @(p) min(min(hlead+0.3*dcircle(p,0,0,0),htrail+0.3*dcircle(p,1,0,0)),hmax);
% fh = @(p) min(min(min(hlead+0.3*dcircle(p,0,0,0), htrail+0.3*dcircle(p,1,0,0)), hlead+0.2*abs(dpoly(p, [0,0; 1,0]))), hmax);
fh = @(p) min(min(min(min(min(min(min(min(min(min(hlead+0.1*dcircle(p,0,0,0), htrail+0.3*dcircle(p,1,0,0)), ...
    0.02+0.04*abs(dpoly(p, [0.15, 0; 0.15, 1.1]))),...
    0.02+0.04*abs(dpoly(p, [0.25, 0; 0.25, 1.1]))),...
    0.02+0.04*abs(dpoly(p, [0.35, 0; 0.35, 1.1]))),...
    0.02+0.04*abs(dpoly(p, [0.45, 0; 0.45, 1.1]))),...
    0.02+0.04*abs(dpoly(p, [0.55, 0; 0.55, 1.1]))),...
    0.02+0.04*abs(dpoly(p, [0.65, 0; 0.65, 1.1]))),...
    0.02+0.04*abs(dpoly(p, [0.75, 0; 0.75, 1.1]))),...
    0.02+0.04*abs(dpoly(p, [0.85, 0; 0.85, 1.1]))), hmax);
% fh = @(p) min(min(min(hlead+0.3*dcircle(p,0,0,0), htrail+0.3*dcircle(p,1,0,0)), 0.05+2*(drectangle(p, x1, x2, y1, y2)>0)), hmax);

N = round(0.1/(0.05/sqrt(2)^nref));
% xi = [linspace(0, 0.1, N), linspace(0.9, 1, N)];
xi = linspace(0.9, 1, N);
xi = xi(:);
yi = sgndist.pars.yfcn(xi);
fix = [fix; xi, yi];
fix = unique(fix, 'rows', 'stable');

% Generate mesh using DistMesh
bbox = [circx-circr, -0.5; circx+circr, circr];
figure;
[p0, t0] = distmesh2d(sgndist.fd, fh, 0.05/sqrt(2)^nref, bbox, fix, 1000);
xcg0 = p0'; e2vcg0 = t0';

% Label boundaries
figure; simpplot(p0, t0); hold on;
plot(gca, fix(:, 1), fix(:, 2), 'ks');

[~, f2n] = define_nodes_bndy_master_simp(2, 1);
bndlbl_fcn = @(x_) label_boundary_nacasym0(x_, circx, circr, 1e-4, gca);
e2bnd = construct_e2bnd_from_bndlbl(bndlbl_fcn, xcg0, e2vcg0, f2n);

% Create mesh for each PORDER required and save to MAT file
xcg = xcg0; e2vcg = e2vcg0;
msh = create_mesh('simp', xcg, e2vcg, e2bnd);

% Save to MAT file
save(sprintf('_mesh/_meshes/nacasym0cfg%d-simp-nref%dp%d', cfg, nref, 1), ...
    'xcg', 'e2vcg', 'e2bnd', 'sgndist_info');

end

function bndlbl = label_boundary_nacasym0(xfc, circx, circr, tol, ax)
%LABEL_BOUNDARY_NACASYM0 Description

if all(xfc(2,:)<tol)
    bndlbl = 1;
    if ~isempty(ax), plot(ax, xfc(1, :), xfc(2, :), 'bo-', 'linewidth', 3); end
elseif all((xfc(1,:)-circx).^2+xfc(2,:).^2>circr.^2-tol)
    bndlbl = 3;
    if ~isempty(ax), plot(ax, xfc(1, :), xfc(2, :), 'ro-', 'linewidth', 3); end
else
    bndlbl = 2;
    if ~isempty(ax), plot(ax, xfc(1, :), xfc(2, :), 'ko-', 'linewidth', 3); end
end

end