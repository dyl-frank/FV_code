function varargout = load_mesh(mshnm, etype, nref, porder, map, dire)
%LOAD_MESH Load mesh from database.
%
% Input arguments
% ---------------
%   MSHNM : string : Prefix of mesh file
%
%   NREF : number : Level of refinement (usually = 0)
%
%   ETYPE, PORDER : See notation.m
%
%   DIRE: string : Path to _meshes directory. Default is CaMOdb\_meshes\
%     (if PC) and CaMOdb/_meshes/ (otherwise).
%
% Output arguments
% ----------------
%   MSH : See notation.m

delim = '/';
if ispc, delim='\'; end
if nargin < 5, map = []; end
if nargin < 6, dire=sprintf('.%s_mesh%s_meshes%s', delim, delim, delim); end
fname = sprintf('%s%s-%s-nref%dp%d.mat', dire, mshnm, etype, nref, porder);
dat = load(fname);

% Setup signed distance function
sgndist = [];
if isfield(dat, 'sgndist_info')
    sgndist = feval(dat.sgndist_info{1}, dat.sgndist_info{2:end});
end

% Apply mapping to nodes
if ~isempty(map)
    dat.xcg = map(dat.xcg);
end

% Return either msh or [xcg, e2vcg, e2bnd]
if nargout == 1
    %if isfield(dat, 'sgndist'), sgndist = dat.sgndist; else, sgndist = []; end
    msh = create_mesh(etype, dat.xcg, dat.e2vcg, dat.e2bnd, sgndist);
    varargout = {msh};
elseif nargout == 3
    varargout = {dat.xcg, dat.e2vcg, dat.e2bnd};
elseif nargout == 4
    varargout = {dat.xcg, dat.e2vcg, dat.e2bnd, sgndist};
else
    error('Number of output arguments must be 1 (msh), 3 (xcg, e2vcg, e2bnd), or 4');
end

end