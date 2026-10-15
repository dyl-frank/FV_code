function [xcg, e2vcg] = remove_renumber_nodes(xcg0, e2vcg0)
%REMOVE_ELEMENTS_RENUMBER_NODES Remove unused nodes and renumber

% Renumber nodes so continuous
[I, ~, J] = unique(e2vcg0(:));
Ip = 1:numel(I); Ip = Ip(:);
J = reshape(J, size(e2vcg0));
e2vcg = Ip(J);

% Remove missing nodes
xcg = xcg0(:, I);

end