function [xq, G, detG, Gi, xqf, sigf, Gf, Gif, Nf] = compute_transf_quant_ndim(xe, Qv, Qvf, r2z, N0)
%COMPUTE_TRANSF_QUANT_NDIM Evaluate transformation quantities for a single
%element given the nodal coordinates of the element in physical space (XE)
%and the basis functions (and their derivatives) of the element.
%
%Input arguments
%---------------
%  XE, QV, QVF, R2Z, N0 : See notation.m
%
%Output arguments
%----------------
%  XQ, DETG, GI, XQF, SIGF, GIF, NF : See notation.m

% Extract information from input
ndim = size(xe, 1);
nf = size(N0, 2);
[nvpe, ~, nx] = size(Qv);
nxf = size(Qvf, 3);

% Preallocate arrays
% xq = zeros(ndim, nx);
detG = zeros(nx, 1);
% G = zeros(ndim, ndim, nx);
Gi = zeros(ndim, ndim, nx);

% xqf = zeros(ndim, nxf, nf);
sigf = zeros(nxf, nf);
% Gf = zeros(ndim, ndim, nxf, nf);
Gif = zeros(ndim, ndim, nxf, nf);
Nf = zeros(ndim, nxf, nf);

% Compute transformation volume terms
A = reshape(xe*reshape(Qv, [nvpe, (ndim+1)*nx]), [ndim, ndim+1, nx]);
xq = reshape(A(:, 1, :), [ndim, nx]);
G = reshape(A(:, 2:end, :), [ndim, ndim, nx]);
for k = 1:nx
%     xq(:, k) = xe*Qv(:, 1, k);
%     G_ = xe*Qv(:, 2:end, k);
%     G(:, :, k) = G_;
    G_ = G(:, :, k);
    detG(k) = det(G_);
    Gi(:, :, k) = inv(G_);
end

% Compute transformation face terms
A = reshape(xe*reshape(Qvf, [nvpe, (ndim+1)*nxf*nf]), [ndim, ndim+1, nxf, nf]);
xqf = reshape(A(:, 1, :, :), [ndim, nxf, nf]);
Gf = reshape(A(:, 2:end, :, :), [ndim, ndim, nxf, nf]);
for f = 1:nf
    for k = 1:nxf
%         xqf(:, k, f) = xe*Qvf(:, 1, k, f);
%         Gf_ = xe*Qvf(:, 2:end, k, f);
%         Gf(:, :, k, f) = Gf_;
        Gf_ = Gf(:, :, k, f);
        Gif(:, :, k, f) = inv(Gf_);
        n_ = det(Gf_)*(Gif(:, :, k, f)'*N0(:, f));
        Nf(:, k, f) = n_/norm(n_);
        if ndim == 1, sigf(k, :) = [1, 1]; continue; end
        Ff = Gf_*r2z(:, 2:end, k, f);
        sigf(k, f) = sqrt(det(Ff'*Ff));
    end
end

end