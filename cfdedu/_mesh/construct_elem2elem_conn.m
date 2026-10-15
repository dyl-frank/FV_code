function e2e = construct_elem2elem_conn(e2vcg, f2n)
%CONSTRUCT_ELEM2ELEM_CONN Construct element-to-element connectivity

% Extract information from input
nelem = size(e2vcg, 2);
[nvf, nf] = size(f2n);

% Construct mapping from global face number to nodes and elements
% to global face number by first constructing local faces, i.e.,
% e2vcg(f2v(:, f), e), and using "unique" command to define global face
% numbering and index into unique array becomes e2f (element-to-face
% mapping)
f2cg = zeros(nvf, nelem, nf);
for f = 1:nf
    f2cg(:, :, f) = e2vcg(f2n(:, f), :);
end
f2cg = reshape(f2cg, [nvf, nelem*nf]);
[~, JC, IC] = unique(sort(f2cg, 1)', 'rows');
f2cg = f2cg(:, JC);
e2f = reshape(IC, [nelem, nf])';

% Extract the first and last occurrence of each global face number
% to get linear index (combines local face number and element number)
% of elements that contain each global face
[~, I1, ~] = unique(e2f, 'first');
[~, I2, ~] = unique(e2f, 'last');

% Convert linear index to multi-index to get local face number
% and element number and construct face-to-element mapping for each
E1 = floor((I1-1)/nf)+1; F1 = I1-nf*(E1-1);
E2 = floor((I2-1)/nf)+1; F2 = I2-nf*(E2-1);
f2e_elem = [E1, E2];
f2e_face = [F1, F2];

% Construct element-to-element connectivity directly from face-to-element
% connectivity, use NaN if a local face of a given element touches a
% boundary.
%   e2e(1, i, j) - element adjacent to face i of element j
%   e2e(2, i, j) - local element face of element e2e(i, 1, j) that connects
%                  to face i of element j
nfg = size(f2cg, 2);
e2e = nan(2, nf, nelem);
for fg = 1:nfg
    e1 = f2e_elem(fg, 1); e2 = f2e_elem(fg, 2);
    if e1 == e2, continue; end % boundary face
    f1 = f2e_face(fg, 1); f2 = f2e_face(fg, 2);
    e2e(:, f1, e1) = [e2; f2];
    e2e(:, f2, e2) = [e1; f1];
end

end