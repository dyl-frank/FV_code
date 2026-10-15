function n2e = create_node2elem_map_cart(nnode, e2vcg)
%CREATE_NODE2ELEM_MAP_CART Create node-to-element mapping for Cartesian
%mesh.
%
%Input arguments
%---------------
% NNODE, E2VCG : See notation.m
%
%Output arguments
%----------------
% N2E : See notation.m

% Note: nnode not necessarily equal to max(e2vcg(:)) (e.g., periodic)

% Extract information from input
[nvpe, nelem] = size(e2vcg);
ndim = round(log(nvpe)/log(2));

% Mapping from local node number to local element number
n2e_loc = nvpe:-1:1; % checked geometrically for ndim=1,2,3

% Create node-to-element mapping (local element ordering defined above)
n2e = nan(2^ndim, nnode);
for e = 1:nelem
    for k = 1:nvpe
        n2e(n2e_loc(k), e2vcg(k, e)) = e;
    end
end

end