function Q = eval_interp_simp_lagrange(xk, x)
%EVAL_INTERP_SIMP_LAGRANGE Evaluate interpolation functions for simplex
%using Lagrange polynomials (number of spatial dimensions and polynomial
%degree of completeness determined from the nodes of the element XK).
%
%Input arguments
%---------------
%   XK0 : Array (NV0,) : Nodes at which Lagrange polynomials interpolate
%    values (nodes defining Lagrange polynomials) in each dimension.
%
%   X : Array (NDIM, NX) : Points at which Lagrange polynomials are
%     evaluated. 
%
%Output arguments
%----------------
%   Q : Array (NV, NDIM+1, NX) : Lagrange interpolation functions (NV) and
%     their derivative evaluated at each point in X. Q(i, 1, j) = value of
%     ith interpolation function evaluated at X(:, j), i.e., Q(i, 1, j) =
%     phi_i(X(j)). Q(i, 1+k, j) = kth partial derivative of ith
%     interpolation function evaluated at X(:, j), i.e., Q(i, 1+k, j) =
%     d(phi_i)/d(x_k))(X(:, j).

% Extract information from input
[ndim, nv] = size(xk);
nx = size(x, 2);

% Handle case where ndim == 0 as special case, assuming nv = nx = 1
if ndim == 0
    Q = ones(1, 1, 1);
    return;
end

% Handle case where nv == 1 (porder == 0)
if nv == 1
    Q = zeros(nv, ndim+1, nx);
    Q(:, 1, :) = 1;
    return;
end

% Determine polynomial order
porder = get_porder_from_nnpe('simp', ndim, nv);

% Evaluate Vandermone matrix of appropriate order at element nodes and
% evaluation points
[Vh, ~] = eval_vander_simp(porder, xk);
[Vt, dVt] = eval_vander_simp(porder, x);

% Form interpolation functions evaluated at points
Q = zeros(nv, ndim+1, nx);
Q(:, 1, :) = Vh'\Vt';

% Form derivatives of interpolation functions evaluated at points
for j = 1:ndim
    Q(:, 1+j, :) = Vh'\dVt(:, :, j)';
end

end