function lfcnsp = create_polysp_nodal_simp(ndim, porder, z, r)
%CREATE_POLYSP_NODAL_SIMP Create structure defining local function space
%(Pk) master simplex element. 
%
%Input arguments
%---------------
%   NDIM, PORDER : See notation.m
%
%   Z : Array (NDIM, NPT) : Points in master domain (\Omega_\square)
%     at which to evaluate basis functions
%
%   R : Array (NDIM, NPT_FC) : Point in master boundary (\Gamma_\square)
%     at which to evaluate boundary parametrization
%
%Output arguments
%----------------
%   LFCNSP : See notation.m

% Create geometry structure and extract information
geom = create_master_geom('simp', ndim, porder);
zk = geom.zk; f2n = geom.f2n;
nn = size(zk, 2); nf = size(f2n, 2);

% Defaults for evaluation points
if nargin < 3 || isempty(z), z = zk; end
if nargin < 4 || isempty(r), r = geom.rk; end
nr = size(r, 2);
 
% Basis functions, volume and faces
Qv = eval_interp_simp_lagrange(zk, z);

% Evaluate mapping from face parametrized domain (ndim-1) to actual domain (ndim)
r2z = geom.eval_bndmap(r);

% Basis functions, faces
Qvf = zeros(nn, ndim+1, nr, nf);
for f = 1:nf
    Qvf(:, :, :, f) = eval_interp_simp_lagrange(zk, squeeze(r2z(:, 1, :, f)));
end

% % Create element structures
lfcnsp = struct('desc', 'P', 'geom', geom, ...
                'z', z, 'r', r, 'r2z', r2z, ...
                'Qv', Qv, 'Qvf', Qvf, ...
                'eval_face2vol_map', @(r_) eval_bndmap_master_simp(ndim, r_), ...
                'eval_basis_vol', @(z_) eval_interp_simp_lagrange(zk, z_), ...
                'eval_basis_face', @(r_) eval_interp_simp_lagrange_bnd(zk, r_));

end

function [Qvf] = eval_interp_simp_lagrange_bnd(zk, r)

nr = size(r, 2);
[ndim, nnpe] = size(zk);
r2z = eval_bndmap_master_simp(ndim, r);
nf = size(r2z, 4);

Qvf = zeros(nnpe, ndim+1, nr, nf);
for f = 1:nf
    Qvf(:, :, :, f) = eval_interp_simp_lagrange(zk, squeeze(r2z(:, 1, :, f)));
end

end