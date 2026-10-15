function msh = create_mesh(etype, xcg, e2vcg, e2bnd, sgndist, e2vcg_per)
%CREATE_MESH Create mesh structure from the element type, nodes,
%connectivity, and boundary information.
%
% Input arguments
% ---------------
%   ETYPE, XCG, E2VCG, E2BND : See notation.m
%
%   E2VCG_PER : Periodic version of E2VCG
%
% Output arguments
% ----------------
%   MSH : See notation.m

% Extract information from input
ndim = size(xcg, 1);
[nnpe, nelem] = size(e2vcg);

% Determine polynomial order from number of nodes per element and etype
% and create geometry
porder = get_porder_from_nnpe(etype, ndim, nnpe);
lfcnsp = create_polysp_nodal(etype, ndim, porder);
nf = size(lfcnsp.geom.f2n, 2);

% Default arguments
if nargin < 4 || isempty(e2bnd), e2bnd = nan(nf, nelem); end
if nargin < 5, sgndist = []; end
if nargin < 6, e2vcg_per = e2vcg; end

% Setup element-to-element connectivity
e2e = construct_elem2elem_conn(e2vcg_per, lfcnsp.geom.f2n);

% One-point (second-order) quadrature rule
zq = mean(lfcnsp.geom.zk, 2);
rq = mean(lfcnsp.geom.rk, 2);
if strcmpi(etype, 'hcube')
    wq = 2^ndim; wqf = 2^(ndim-1);
elseif strcmpi(etype, 'simp')
    wq = (1/factorial(ndim))*abs(det([lfcnsp.geom.zk; ones(1, ndim+1)]));
    wqf = (1/factorial(ndim-1))*abs(det([lfcnsp.geom.rk; ones(1, ndim)]));
else
    error('Element not supported');
end
qrule = struct('wq', wq, 'zq', zq, 'wqf', wqf, 'rq', rq);

% Transformation information
Qv = lfcnsp.eval_basis_vol(qrule.zq);
Qvf = lfcnsp.eval_basis_face(qrule.rq);
r2z = lfcnsp.geom.eval_bndmap(qrule.rq);

xc = zeros(ndim, nelem);
xcf = zeros(ndim, nf, nelem);
dx = zeros(ndim, nelem);
Nf = zeros(ndim, nf, nelem);
ve = zeros(1, nelem);
vf = zeros(nf, nelem);
Tv = zeros([size(Qv), nelem]);
Tvf = zeros([size(Qv), nf, nelem]);
for e = 1:nelem
    xe = xcg(:, e2vcg(:, e));
    dx(:, e) = max(xe, [], 2)-min(xe, [], 2);
    [xc(:, e), ~, ve(:, e), Gi, xcf(:, :, e), vf(:, e), ~, Gif, Nf(:, :, e)] = ...
        compute_transf_quant_ndim(xe, Qv, Qvf, r2z, lfcnsp.geom.N);
    Tv(:, 1, e) = Qv(:, 1);
    Tv(:, 2:end, e) = Qv(:, 2:end)*Gi;
    for f = 1:nf
        Tvf(:, 1, f, e) = Qvf(:, 1, 1, f);
        Tvf(:, 2:end, f, e) = Qvf(:, 2:end, 1, f)*Gif(:, :, 1, f);
    end
end
ve = ve*qrule.wq;
vf = vf*qrule.wqf;

% For simplices, the bounding-box extent (dx above) overestimates the length
% scale that enters the CFL condition; use the inradius-type length
% 2|K|/|dK| instead (equals the inradius for a triangle and dx/2 for a square).
% Only the time step estimates use dx for simplex meshes; the Cartesian
% reconstruction/ghost-cell code (which needs the true cell widths) is unaffected.
if strcmpi(etype, 'simp')
    dx = repmat(2*ve./sum(vf, 1), [ndim, 1]);
end
transf_data = struct('xc', xc, 'xcf', xcf, 'Nf', Nf, 've', ve, 'vf', vf, ...
    'dx', dx, 'Tv', Tv, 'Tvf', Tvf);

% Create geometry transformation data, setup face information
% (face-to-node, element-to-face, face-to-element), and create
% mesh structure
msh = struct('ndim', ndim, 'porder', porder, 'etype', etype, ...
             'xcg', xcg, 'e2vcg', e2vcg, 'e2bnd', e2bnd, 'e2e', e2e, ...
             'lfcnsp', lfcnsp, 'sgndist', sgndist, 'transf_data', transf_data);

% Check if conforming
A = ~isnan(msh.e2bnd) | ~isnan(squeeze(msh.e2e(1,:,:)));
if ~all(A(:))
    warning('Resulting mesh is not conforming');
end

end