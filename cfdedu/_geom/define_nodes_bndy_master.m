function [zk, f2n, d2n, v2n, N] = define_nodes_bndy_master(etype, ndim, porder)
%CREATE_NODES_BNDY_MASTER Create nodal distribution,
%faces/edges/vertices of NDIM-dimensional simplex element of order PORDER.
%
%Input arguments
%---------------
%   NDIM, PORDER : See notation.m
%
%Output arguments
%----------------
%   ZK, F2N, D2N, V2N, N : See notation.m

if strcmpi(etype, 'simp')
    [zk, f2n, d2n, v2n, N] = define_nodes_bndy_master_simp(ndim, porder);
elseif strcmpi(etype, 'hcube')
    [zk, f2n, d2n, v2n, N] = define_nodes_bndy_master_hcube(ndim, porder);
else
    error('Not supported');
end

end