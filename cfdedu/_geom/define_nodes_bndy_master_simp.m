function [zk, f2n, d2n, v2n, N] = define_nodes_bndy_master_simp(ndim, porder)
%CREATE_NODES_BNDY_MASTER_SIMP Create nodal distribution,
%faces/edges/vertices of NDIM-dimensional simplex element of order PORDER.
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
nf = ndim+1;
nd = ndim*(ndim+1)/2;
nv = ndim+1;

% Create nodal distribution for simplex
zk = tensprod_vector_from_onedim_unif(linspace(0, 1, porder+1), ndim);
zk = zk(:, sum(zk, 1)<=1.0);
if porder == 0, zk = 0.5*ones(ndim, 1); end

% Create a helper matrix as a tensor product of 1:porder+1 that will assist
% in extract face information for the faces of the unit simplex that
% parallel faces of the regular hcube
shp = (porder+1)*ones(1, ndim);
M = nan(shp);
cnt = 0;
nn_dm1 = 0;
for i=1:numel(M)
    idx = cell(1, ndim);
    [idx{:}] = ind2sub(shp, i);
    idx = cell2mat(idx);
    if sum(idx-1)>porder, continue; end
    if sum(idx-1)==porder, nn_dm1=nn_dm1+1; end
    cnt = cnt + 1;
    M(i) = cnt;
end

% Create mapping from face to nodes of element, first ndim faces (aligned
% with coordinate axes, i.e., parallel to faces of regular hcube)
f2n = zeros(nn_dm1, nf);
for i = 1:ndim
    idx = cell(1, ndim);
    [idx{:}] = deal(1:porder+1);
    
    idx{i} = 1;
    nodes = sort(squeeze(M(idx{:})));
    f2n(:, i) = nodes(~isnan(nodes));
end

% Create mapping from face to nodes for the inclined face
cnt=0;
for i=1:numel(M)
    idx = cell(1, ndim);
    [idx{:}] = ind2sub(shp, i);
    idx = cell2mat(idx);
    if sum(idx-1)==porder, cnt=cnt+1; f2n(cnt, end) = M(i); end
end

% Create mapping from vertices to nodes of element
M0 = tensprod_vector_from_onedim_unif([1, porder+1], ndim);
M0 = M0(:, sum(M0, 1)<=porder+ndim);
v2n = zeros(1, nv);
for k = 1:nv
    idx = num2cell(M0(:, k));
    v2n(k) = M(idx{:});
end

% Create mapping from edge to nodes of element
ed0 = reshape(v2n(construct_simp_edges_p1(1:nv)), [2, nd]);
d2n = nan(porder+1, nd);
for k = 1:nd
    zk0 = zk(:, ed0(1, k));
    zk1 = zk(:, ed0(2, k));
    v = zk1-zk0; v = v/norm(v);
    dz = bsxfun(@minus, zk, zk0);
    dz_nrm = sqrt(sum(dz.^2, 1));
    cth = v'*dz./dz_nrm;
    idx = find(dz_nrm < 1e-8 | abs(cth-1) < 1e-8);
    [~, I] = sort(idx);
    d2n(:, k) = idx(I);
end

% Create unit normals for each face
N = zeros(ndim, nf);
for i = 1:ndim
    N(i, i) = -1;
end
N(:, end) = 1/sqrt(ndim);

end