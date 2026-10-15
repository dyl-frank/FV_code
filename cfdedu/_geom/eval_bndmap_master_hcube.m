function r2z = eval_bndmap_master_hcube(ndim, r)
%EVAL_BNDMAP_MASTER_HCUBE Evaluate mapping from boundary parameter to the
%coordinate (on the face) for the master hypercube.
%
%Input arguments
%---------------
%   NDIM : See notation.m
%
%   R : Array (NDIM, NPT_FC) : Point on master boundary (\Gamma_\square)
%     at which to evaluate boundary parametrization (defaults to RK).
%
%Output arguments
%----------------
%   R2Z : See notation.m


% Extract information from input
nr = size(r, 2);

% Evaluate nodes/face-to-node and nodal basis for p=1 element
[zk_p1, f2n_p1, ~, ~, ~] = define_nodes_bndy_master_hcube(ndim, 1);
zk0_p1 = unique(zk_p1(1, :));
Qf = reshape(eval_interp_hcube_lagrange(zk0_p1, r), [2^(ndim-1), ndim*nr]);

% Mapping from face parametrized domain (ndim-1) to actual domain (ndim)
nf = size(f2n_p1, 2);
r2z = zeros(ndim, ndim, nr, nf);
for f = 1:nf
    r2z(:, :, :, f) = reshape(zk_p1(:, f2n_p1(:, f))*Qf, [ndim, ndim, nr]);
end

end