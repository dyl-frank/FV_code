function msh = create_mesh_cart_with_ghost_cells(msh0)
%CREATE_MESH_CART_WITH_GHOST_CELLS Create a Cartesian mesh with ghost cells
%from a Cartesian mesh (without ghost cells). Elements are ordered such
%that the first N elements of msh agree with the first N elements of msh0;
%the ghost cells are elements msh0.nelem+1:msh.nelem. There is no guarantee
%on the ordering of the nodes (in general they will not agree between msh
%and msh0).
%
% Example
% -------
% xcart = {linspace(0, 1, 10), linspace(0, 1, 10)};
% sgndist = struct('fd', @(p_) drectangle(p_,0,1,0,1), 'pars', []);
% bndlbl_fcn = @(x_) 1;
% msh0 = create_cart_mesh(xcart, sgndist, bndlbl_fcn, true);
% msh = create_mesh_cart_with_ghost_cells(msh0);

% Extract information from input
ndim = size(msh0.xcg, 1);
[nnpe, nelem0] = size(msh0.e2vcg);
nfpe = size(msh0.lfcnsp.geom.f2n, 2);

% Convert input mesh to DG format
xdg0 = reshape(msh0.xcg(:, msh0.e2vcg), [ndim, nnpe, nelem0]);

% Determine the number of boundary faces (because this is the number of
% ghost cells) and preallocate
nbnd_fc = sum(~isnan(msh0.e2bnd(:)));
xdg = zeros(ndim, nnpe, nelem0+nbnd_fc);
xdg(:, :, 1:nelem0) = xdg0;

% Populate ghost nodes
cnt = 1;
for e = 1:nelem0
    dx = msh0.transf_data.dx(:, e);
    for f = 1:nfpe
        if ~isnan(msh0.e2bnd(f, e))
            % Extract direction to offset existing element
            N = msh0.lfcnsp.geom.N(:, f);

            % Extract distance to offset existing element
            dim = 1+mod(f-1, ndim);
            ds = dx(dim);
            
            % Displace existing element to form ghost element
            xe = bsxfun(@plus, xdg0(:, :, e), ds*N);
            xdg(:, :, nelem0+cnt) = xe;
            cnt = cnt+1;
        end
    end
end

% Define connectivity from unassembled elements
[xcg, e2vcg] = construct_conn_from_xdg(xdg);

% Define boundary mapping; boundary labels irrelevant because all
% boundaries consist of ghost cells
bndlbl_fcn = @(x_) 1;
e2bnd = construct_e2bnd_from_bndlbl(bndlbl_fcn, xcg, e2vcg, msh0.lfcnsp.geom.f2n);

% Create mesh
msh = create_mesh('hcube', xcg, e2vcg, e2bnd, msh0.sgndist);
msh.xcart = msh0.xcart;
msh.e2vcg_per = e2vcg;
msh.n2e = create_node2elem_map_cart(size(xcg, 2), e2vcg);
msh.nodes_nonghost = unique(msh.e2vcg(:, 1:nelem0));
msh.nelem_nonghost = nelem0;

end