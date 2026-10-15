
%% Cartesian mesh, box

% Setup distance function (trivial in this case)
sgndist = struct('fd', @(p_) -ones(1,size(p_,1)), 'pars', []);

% Label boundaries
bndlbl_fcn = @(x_) 1*all(x_(1,:)<1e-12) + 2*all(x_(2,:)<1e-12) + ...
    3*all(x_(1,:)>1-1e-12) + 4*all(x_(2,:)>1-1e-12);

% Create mesh
is_periodic = false;
xcart = {linspace(0, 1, 10), linspace(0, 1, 10)};
msh = create_cart_mesh(xcart, sgndist, bndlbl_fcn, is_periodic);

% Plot mesh, highlight each boundary
for k = 1:4
    viz_fcnsp_msh_legacy([], msh, [], [], k);
    title(['Boundary ', num2str(k)]);
end

% Create elementwise constant function
xc = msh.transf_data.xc;
U = sin(2*pi*xc(1,:)).*cos(2*pi*xc(2,:));
viz_fcnsp_msh_legacy([], msh, U);

% Create elementwise linear function
x = msh.xcg(:, msh.e2vcg);
U = sin(2*pi*x(1,:)).*cos(2*pi*x(2,:));
viz_fcnsp_msh_legacy([], msh, U);

% Create periodic mesh
msh_per = create_cart_mesh(xcart, sgndist, bndlbl_fcn, true);
msh.e2bnd % compare to msh_per.e2bnd
msh_per.e2bnd

%% Cartesian mesh, difference of rectangles, ghost cells

% Setup distance function (difference of rectangles)
sgndist = struct('fd', @(p_) ddiff(drectangle(p_,0,3,0,1), drectangle(p_,0.6,3,0,0.2)), 'pars', []);

% Label boundaries
bndlbl_fcn = @(x_) 1*all(x_(1,:)<1e-12) + 2*all(x_(1,:)>3-1e-12) + ...
    3*(~all(x_(1,:)<1e-12)&~all(x_(1,:)>3-1e-12));

% Create mesh, visualize
is_periodic = false;
xcart = {linspace(0, 3, 15), linspace(0, 1, 5)};
msh = create_cart_mesh(xcart, sgndist, bndlbl_fcn, false);
viz_fcnsp_msh_legacy([], msh);

% Create mesh with ghost cells, plot center of non-ghost cells
mshg = create_mesh_cart_with_ghost_cells(msh);
viz_fcnsp_msh_legacy([], mshg);
xc = msh.transf_data.xc;
plot(xc(1,:), xc(2,:), 'ro');

%% Unstructured mesh, NACA

% Load mesh, visualize
msh = load_mesh('regpoly0cfg2', 'simp', 0, 1);
viz_fcnsp_msh_legacy([], msh);

% Plot element/face centers
xc = msh.transf_data.xc;
plot(xc(1,:), xc(2,:), 'ro');

mkflt = @(x) x(:);
xcf = msh.transf_data.xcf;
plot(mkflt(xcf(1,:,:)), mkflt(xcf(2,:,:)), 'bx');

% Plot outward normals
N = msh.transf_data.Nf;
quiver(mkflt(xcf(1,:,:)), mkflt(xcf(2,:,:)), mkflt(N(1,:,:)), mkflt(N(2,:,:)));

%% Unstructured mesh, ND

% Load mesh, visualize
msh = load_mesh('nd0', 'simp', 0, 1);
viz_fcnsp_msh_legacy([], msh);