function ed = construct_simp_edges_p1(v)
%CONSTRUCT_SIMP_EDGES_P1 Construct edges of p=1 simplex in d-dimensions.
ed = sort(tensprod_vector_from_onedim_unif(v, 2), 1);
ed = ed(:, ed(1, :)~=ed(2, :));
ed = unique(ed', 'rows')';
end