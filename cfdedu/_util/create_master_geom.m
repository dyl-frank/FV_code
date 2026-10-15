function geom = create_master_geom(etype, ndim, porder)
%CREATE_MASTER_GEOM Create nodal distribution,  faces/edges/vertices of
%NDIM-dimensional element of type ETYPE of order PORDER.
%
%Input arguments
%---------------
%   ETYPE, NDIM, PORDER : See notation.m
%
%Output arguments
%----------------
%   GEOM : See notation.m

if strcmpi(etype, 'simp')
    rk = define_nodes_bndy_master_simp(ndim-1, porder);
    [zk, f2n, d2n, v2n, N] = define_nodes_bndy_master_simp(ndim, porder);
    eval_bndmap = @(r_) eval_bndmap_master_simp(ndim, r_);
elseif strcmpi(etype, 'hcube')
    rk = define_nodes_bndy_master_hcube(ndim-1, porder);
    [zk, f2n, d2n, v2n, N] = define_nodes_bndy_master_hcube(ndim, porder);
    eval_bndmap = @(r_) eval_bndmap_master_hcube(ndim, r_);
else
    error('Not supported');
end

% Create geometry structure
geom = struct('etype', etype, 'porder', porder, ...
              'rk', rk, 'zk', zk, 'f2n', f2n, ...
              'd2n', d2n, 'v2n', v2n, 'N', N, ...
              'eval_bndmap', eval_bndmap);

end