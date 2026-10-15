function msh = create_cart_mesh(xcart, sgndist, bndlbl_fcn, is_periodic)
%CREATE_CART_MESH Create Cartesian mesh
%
%Input arguments
%---------------
% XCART : Cell array (ndim,) : XCART{I} is an array containing the nodal
%   coordinates in the Ith direction
%
% SGNDIST : See notation.m
%
% BNDLBL_FCN : Function (x_) : A function that accepts the nodes on the
%   face of a boundary element and returns the appropriate boundary label
%
% IS_PERIODIC : bool : Whether to make mesh/domain periodic
%
%Output arguments
%----------------
% MSH: See notation.m

% Extract information from input
ndim = numel(xcart);
nn_per_dim = cellfun(@(v_) numel(v_), xcart);
nel_per_dim = nn_per_dim-1;
nelem = prod(nel_per_dim);
lfcnsp = create_polysp_nodal('hcube', ndim, 1);
periodic_dims = [];
if is_periodic, periodic_dims = 1:ndim; end

% Create nodal coordinates
X = cell(1, ndim);
[X{:}] = ndgrid(xcart{:});
xcg_ = cellfun(@(v_)v_(:), X, 'UniformOutput', false);
xcg = [xcg_{:}]';

% Create ndim array of all node numbers and indices into it that will help
% extract node numbers for each element
if ndim == 1
    M = 1:nel_per_dim+1;
else
    M = reshape(1:prod(nel_per_dim+1), [nel_per_dim+1]);
end
idx_start = cell(1, ndim);
idx_offset = cell(1, ndim);
for k = 1:ndim
    idx_start{k} = 1:nel_per_dim(k);
    idx_offset{k} = 1:2;
end
strt = M(idx_start{:}); strt = strt(:);
off = M(idx_offset{:}); off = off(:)-1;

% Create connectivity matrix
e2vcg = zeros(2^ndim, nelem);
for e=1:nelem
    e2vcg(:, e) = strt(e) + off;
end

% Create nodal coordinates in elementwise form
xdg = reshape(xcg(:, e2vcg), [ndim, size(e2vcg)]);

% Remove elements based on signed distance function
xdg_cntr = reshape(mean(xdg,2), [ndim, size(e2vcg, 2)]);
el2keep = sgndist.fd(xdg_cntr')<0;
xdg = xdg(:, :, el2keep);

% Create connectivity
[xcg, e2vcg] = construct_conn_from_xdg(xdg);

% Adjust connectivity if periodic
xcg_per = xcg; e2vcg_per = e2vcg;
if numel(periodic_dims)>0
    lims(:, 1) = min(xcg, [], 2);
    lims(:, 2) = max(xcg, [], 2);
    for d = periodic_dims(:)'
        idx_dim = setdiff(1:ndim, d);
        idx_bnd_min = find(xcg(d,:)==lims(d,1));
        idx_bnd_max = find(xcg(d,:)==lims(d,2));
        for k = 1:numel(idx_bnd_max)
            nd_max = idx_bnd_max(k);
            dx = bsxfun(@minus, xcg(idx_dim, idx_bnd_min), xcg(idx_dim, idx_bnd_max(k)));
            nd_min = idx_bnd_min(all(abs(dx)<1e-14, 1));
            e2vcg_per(e2vcg_per==nd_max) = nd_min;
        end
    end
    [xcg_per, e2vcg_per] = remove_renumber_nodes(xcg_per, e2vcg_per);
end

% Create element boundary labels
e2bnd = construct_e2bnd_from_bndlbl(bndlbl_fcn, xcg_per, e2vcg_per, lfcnsp.geom.f2n);

% Create mesh
msh = create_mesh('hcube', xcg, e2vcg, e2bnd, sgndist, e2vcg_per);
msh.xcart = xcart;
msh.e2vcg_per = e2vcg_per;
msh.n2e = create_node2elem_map_cart(size(xcg, 2), e2vcg_per);
msh.nodes_nonghost = 1:size(xcg, 2);
msh.nelem_nonghost = size(e2vcg, 2);

% Check if conforming
A = ~isnan(msh.e2bnd) | ~isnan(squeeze(msh.e2e(1,:,:)));
if ~all(A(:))
    warning('Resulting mesh is not conforming');
end

end