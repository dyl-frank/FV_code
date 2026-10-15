function porder = get_porder_from_nnpe(etype, ndim, nnpe)
%GET_PORDER_FROM_NNPE Get polynomial degree from number of nodes per
%element.

if strcmpi(etype, 'hcube')
    porder = round(nnpe^(1/ndim)-1);
elseif strcmpi(etype, 'simp')
    porder = 0;
    while 1
        nv0 = nchoosek(porder+ndim, ndim);
        if nv0 == nnpe, break; end
        porder = porder+1;
    end
else
    error('etype = %s not supported', etype);
end

end
