function r2z = eval_bndmap_master(etype, ndim, r)
%EVAL_BNDMAP_MASTER Evaluate mapping from boundary parameter to the
%coordinate (on the face) for the master element.
%
%Input arguments
%---------------
%   NDIM : See notation.m
%
%   R : Array (NDIM, NPT_FC) : Point on master boundary (\Gamma_\square)
%     at which to evaluate boundary parametrization (defaults to RK).
%
%Output arguments
%----------------
%   R2Z : See notation.m

if strcmpi(etype, 'hcube')
    r2z = eval_bndmap_master_hcube(ndim, r);
elseif strcmpi(etype, 'simp')
    r2z = eval_bndmap_master_simp(ndim, r);
else
    error('%s geometry not supported', etype);
end

end