function e2bnd = construct_e2bnd_from_bndlbl(bndlbl_fcn, xcg, e2vcg, f2n)
%CONSTRUCT_E2BND_FROM_BNDLBL Label boundaries
%
%Input arguments
%---------------
% BNDLBL_FCN : Function (x_) : A function that accepts the nodes on the
%   face of a boundary element and returns the appropriate boundary label
%
% XCG, EVCG, F2N : See notation.m
%
%Output arguments
%----------------
% E2BND : See notation.m

% Extract information from input
nelem = size(e2vcg, 2);
[nvpf, nf] = size(f2n);

% Extract boundary edges (sort to facilitate search later)
nds = sort(reshape(e2vcg(f2n, :), [nvpf, nf*nelem]), 1);

% Construct e2bnd by looping over only boundary faces and
% calling bndlbl function
e2bnd = nan(nf, nelem);
for e = 1:nelem
    for f = 1:nf
        idx = e2vcg(f2n(:, f), e);
        if sum(ismember(nds', sort(idx(:)'), 'rows')) > 1, continue; end
        x = xcg(:, idx);
        e2bnd(f, e) = bndlbl_fcn(x);
    end
end

end