function [zk, f2n, d2n, v2n, N] = define_nodes_bndy_master_hcube(ndim, porder)
%DEFINE_NODES_BNDY_MASTER_HCUBE Create nodal distribution,
%faces/edges/vertices of NDIM-dimensional hypercube element of order
%PORDER.
%
%Input arguments
%---------------
%   NDIM, PORDER : See notation.m
%
%Output arguments
%----------------
%   ZK, F2N, D2N, V2N, N : See notation.m

% Treat 0-dimensional case (boundary of 1D element) as special case
if ndim == 0
    zk = zeros(0, 1); f2n = []; d2n = []; v2n = []; N = [];
    return;
end

% Extract information from input
nv = 2^ndim;
nd = ndim*2^(ndim-1);
nf = 2*ndim;
nn = (porder+1)^ndim;

% Create nodal distribution for simplex
zk = tensprod_vector_from_onedim_unif(linspace(-1, 1, porder+1), ndim);
if porder == 0, zk = zeros(ndim, 1); end

% Create a helper matrix as a tensor product of 1:porder+1 that will assist
% in extract face information for the faces of the unit hypercube
shp = (porder+1)*ones(1, ndim);
if numel(shp) == 1, shp = [shp, 1]; end
M = reshape(1:nn, shp);

% Create mapping from face to nodes of element, first ndim faces (aligned
% with coordinate axes, i.e., parallel to faces of regular hcube)
f2n = zeros((porder+1)^(ndim-1), nf);
for i = 1:ndim
    idx = cell(1, ndim);
    [idx{:}] = deal(1:porder+1);
    
    idx{i} = 1;
    nodes = sort(squeeze(M(idx{:})));
    f2n(:, i) = nodes(:);
    
    idx{i} = porder+1;
    nodes = sort(squeeze(M(idx{:})));
    f2n(:, i+ndim) = nodes(:);
end

% Create mapping from edge to nodes of element
if ndim == 1
    d2n = [1; porder+1];
else
    M0 = tensprod_vector_from_onedim_unif([1, porder+1], ndim-1);
    d2n = zeros(porder+1, 0);
    for i = 1:ndim
        idx = cell(1, ndim);
        idx{i} = 1:porder+1;
        idx0 = setdiff(1:ndim, i);
        for j = 1:size(M0, 2)
            for k = 1:ndim-1
                idx{idx0(k)} = M0(k, j);
            end
            M1 = M(idx{:});
            d2n = [d2n, M1(:)];
        end
    end
end

% Create mapping from vertices to nodes of element
M0 = tensprod_vector_from_onedim_unif([1, porder+1], ndim);
v2n = zeros(1, nv);
for k = 1:nv
    idx = num2cell(M0(:, k));
    v2n(k) = M(idx{:});
end

% Create unit normals for each face
N = zeros(ndim, nf);
for i = 1:ndim
    N(i, i) = -1;
    N(i, i+ndim) = 1;
end

end