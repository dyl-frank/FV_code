function r2z = eval_bndmap_master_simp(ndim, r)
%EVAL_BNDMAP_MASTER_SIMP Evaluate mapping from boundary parameter to the
%coordinate (on the face) for the master simplex..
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
[zk_p1, f2n_p1] = define_nodes_bndy_master_simp(ndim, 1);
rk_p1 = define_nodes_bndy_master_simp(ndim-1, 1);
Qf = eval_interp_simp_lagrange(rk_p1, r);
Qf = reshape(Qf, [size(Qf, 1), ndim*nr]);

% Mapping from face parametrized domain (ndim-1) to actual domain (ndim)
nf = size(f2n_p1, 2);
r2z = zeros(ndim, ndim, nr, nf);
for f = 1:nf
    r2z(:, :, :, f) = reshape(zk_p1(:, f2n_p1(:, f))*Qf, [ndim, ndim, nr]);
end

end