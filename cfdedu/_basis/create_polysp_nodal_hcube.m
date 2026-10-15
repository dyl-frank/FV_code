function lfcnsp = create_polysp_nodal_hcube(ndim, porder, z, r)
%CREATE_POLYSP_NODAL_HCUBE Create structure defining local function space
%(Qk) master hypercube element. 
%
%Input arguments
%---------------
%   NDIM, PORDER : See notation.m
%
%   Z : Array (NDIM, NPT) : Points in master domain (\Omega_\square)
%     at which to evaluate basis functions
%
%   R : Array (NDIM, NPT_FC) : Point on master boundary (\Gamma_\square)
%     at which to evaluate boundary parametrization
%
%Output arguments
%----------------
%   LFCNSP : See notation.m

% Create geometry structure and extract information
geom = create_master_geom('hcube', ndim, porder);
zk = geom.zk; zk0 = unique(zk(1, :));
nn = size(zk, 2); nf = size(geom.f2n, 2);

% Defaults for evaluation points
if nargin < 3 || isempty(z), z = zk; end
if nargin < 4 || isempty(r), r = geom.rk; end
nr = size(r, 2);
 
% Basis functions, volume
Qv = eval_interp_hcube_lagrange(zk0, z);

% Evaluate mapping from face parametrized domain (ndim-1) to actual domain (ndim)
r2z = geom.eval_bndmap(r);

% Basis functions, faces
Qvf = zeros(nn, ndim+1, nr, nf);
for f = 1:nf
    Qvf(:, :, :, f) = eval_interp_hcube_lagrange(zk0, squeeze(r2z(:, 1, :, f)));
end

% Create local function space structure
lfcnsp = struct('desc', 'Q', 'geom', geom, ...
                'z', z, 'r', r, 'r2z', r2z, ...
                'Qv', Qv, 'Qvf', Qvf, ...
                'eval_basis_vol', @(z_) eval_interp_hcube_lagrange(zk0, z_), ...
                'eval_basis_face', @(r_) eval_interp_hcube_lagrange_bnd(zk0, r_));

end

function Qvf = eval_interp_hcube_lagrange_bnd(zk0, r)
%EVAL_INTERP_HCUBE_LAGRANGE_BND Description

[ndimM1, nr] = size(r);
ndim = ndimM1+1;
r2z = eval_bndmap_master_hcube(ndim, r);
nf = size(r2z, 4);
nnpe = numel(zk0)^ndim;

Qvf = zeros(nnpe, ndim+1, nr, nf);
for f = 1:nf
    Qvf(:, :, :, f) = eval_interp_hcube_lagrange(zk0, squeeze(r2z(:, 1, :, f)));
end

end