function msh = generate_umesh2d_regpoly0(cfg, nref)
%GENERATE_UMESH2D_REGPOLY0 Generate mesh of regular polygon
%
%Input arguments
%---------------
% CFG : Number : Configuration (npts=CFG+3)
%
% NREF : Number : Refinement level
%
%Output arguments
%----------------
% MSH : See notation.m

% Create signed distance function
sgndist = create_sgndist_regpoly0(cfg);
sgndist_info = {'create_sgndist_regpoly0', cfg};
xy = sgndist.pars.xy';
N = size(xy, 1)-1;

% Generate mesh using DistMesh (fix points around sharp features)
fix = xy;
bbox = [min(fix(:, 1)), min(fix(:, 2)); max(fix(:, 1)), max(fix(:, 2))];
[p0, t0] = distmesh2d(sgndist.fd, @huniform, 0.25/sqrt(2)^nref, bbox, fix);
xcg0 = p0'; e2vcg0 = t0';

% Label boundaries
figure; simpplot(p0, t0); hold on;
plot(gca, fix(:, 1), fix(:, 2), 'ks');

seg = zeros(2, 2, N);
for k = 1:N
    seg(:, :, k) = xy(k:k+1, :);
end

[~, f2n] = define_nodes_bndy_master_simp(2, 1);
bndlbl_fcn = @(x_) label_boundary_regpoly0(x_, seg, 1e-6, gca);
e2bnd = construct_e2bnd_from_bndlbl(bndlbl_fcn, xcg0, e2vcg0, f2n);

% Create mesh for each PORDER required and save to MAT file
xcg = xcg0; e2vcg = e2vcg0;
msh = create_mesh('simp', xcg, e2vcg, e2bnd);
save(sprintf('_mesh/_meshes/regpoly0cfg%d-simp-nref%dp%d', cfg, nref, 1), ...
    'xcg', 'e2vcg', 'e2bnd', 'sgndist_info');

end

function [bndlbl] = label_boundary_regpoly0(xfc, seg, tol, ax)
%LABEL_BOUNDARY_REGPOLY0 Description
%
%Input arguments
%---------------
%
%Output arguments
%----------------
%

col = {'bo-', 'ro-', 'mo-', 'co-', 'ko-', 'go-', 'yo-', ...
    'bo--', 'ro--', 'mo--', 'co--', 'ko--', 'go--', 'yo--'};

N = size(seg, 3);
for k = 1:N
    a = (xfc(1,:)-seg(1,1,k)).*(seg(2,2,k)-seg(1,2,k));
    b = (xfc(2,:)-seg(1,2,k)).*(seg(2,1,k)-seg(1,1,k));
    if all(abs(a-b)<tol)  
        bndlbl = k;
        if ~isempty(ax), plot(ax, xfc(1, :), xfc(2, :), col{k}, 'linewidth', 3); end
        return;
    end
end
error('Not supported');

end