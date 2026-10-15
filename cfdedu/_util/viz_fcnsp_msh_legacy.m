function ax = viz_fcnsp_msh_legacy(ax, msh, udg, opts, which_bnd)
%VIZ_FCNSP_MSH_LEGACY Visualize finite element mesh and solution.
%
%Input arguments
%---------------
%   AX : Axes object in which to plot (use [] to create new axis)
%
%   MSH : See notation.m
%
%   UDG : Array (NNODE_PER_ELEM, NELEM) : Scalar quantity defined over the
%     nodes to be plotted (if [], only the mesh will be plotted). 
%
%   OPTS : struct : Visualization options
%     - PLOT_NODES : bool : Whether to plot nodes (false)
%     - PLOT_SURF : bool : Whether to plot as surface (2D only) (false)
%     - PLOT_ELEM : bool : Whether to plot elements (true)
%     - PLOT_ELEM_NUM : bool : Whether to plot element numbers (false)
%
%   WHICH_BND : Array : Boundary tags (values in E2BND) of surfaces to
%      plot (3d) or highlight (2d). Default in 1d/2d is [], default in 3d
%      is all boundary tags.
%
% Output arguments
% ----------------
%   AX : See above

% Extract information from input
porder = msh.porder;
[nv, nelem] = size(msh.e2vcg);
[~, nf] = size(msh.lfcnsp.geom.f2n);
% nsd = msh.nsd;
ndim = msh.ndim;
xcg = msh.xcg;
e2vcg = msh.e2vcg;
e2bnd = msh.e2bnd;
f2n = msh.lfcnsp.geom.f2n;

xdg_ref = reshape(xcg(:, e2vcg), [ndim, size(e2vcg)]);

% Default arguments
if nargin < 3, udg = []; end
if nargin < 4, opts = struct(); end
if nargin < 5
    if ndim < 3
        which_bnd = [];
    elseif ndim == 3
        which_bnd = unique(e2bnd(~isnan(e2bnd(:))));
    end
end

% Extract options
plot_soln = ~isempty(udg);

plot_nodes = false;
if isfield(opts, 'plot_nodes'), plot_nodes = opts.plot_nodes; end

plot_surf = false;
if isfield(opts, 'plot_surf'), plot_surf = opts.plot_surf; end

plot_elem = true;
if isfield(opts, 'plot_elem'), plot_elem = opts.plot_elem; end

plot_elem_num = false;
if isfield(opts, 'plot_elem_num'), plot_elem_num = opts.plot_elem_num; end

% Refine mesh for plotting high-order mesh and solution (1d, 2d only)
if isempty(udg)
    udg = zeros([1, nv, nelem]);
elseif numel(udg) == nelem
    udg = reshape(repmat(udg(:)', [nv, 1]), [1, nv, nelem]);
elseif numel(udg) == nv*nelem
    udg = reshape(udg, [1, nv, nelem]);
else
    error('udg incorrect size');
end

% Create figure, axes (make sure to add onto axes, not overwrite)
if isempty(ax), figure; ax = axes(); end
set(ax, 'NextPlot', 'add');
fh = get(ax, 'Parent'); colormap(fh, 'parula');

% Plot based on dimension
if ndim == 1 % 1d    
    % Plot nodes, if requested; nodes on boundary of elements plotted with
    % o and x, interior nodes plotted with only o.
    xdg_ref = squeeze(xdg_ref(1, :, :));
    if plot_nodes
        xbndy = [xdg_ref(1, :), xdg_ref(end, end)]; xbndy = xbndy(:)';
        xint = squeeze(xdg_ref(2:end-1, :)); xint = xint(:)';
        plot(ax, xbndy, 0*xbndy, 'bo');
        plot(ax, xbndy, 0*xbndy, 'bx');
        plot(ax,  xint,  0*xint, 'bo');
    end
    
    nelem = size(xdg_ref, 2);
    % Plot elements, if requested
    if plot_elem
        for e = 1:nelem
            plot(ax, [xdg_ref(1, e), xdg_ref(end, e)], [0, 0], 'k-', 'linew', 2);
        end
    end
    
    % If the solution is not empty, plot it
    if plot_soln
        for e = 1:nelem
            plot(xdg_ref(:, e), udg(:, e), 'b-', 'linew', 2);
        end
    end

elseif ndim == 2 % 2d
    
    % Prepare solution and mesh
    udg0 = udg(:);
    xdg0 = reshape(xdg_ref, [ndim, nv*nelem]);
    e2vcg0 = reshape(1:nv*nelem, [nv, nelem]);
    
    % Extract index that will extract only vertices of polygon
    if strcmp(msh.etype, 'simp')
        idx = [1, 2, 3];
    elseif strcmp(msh.etype, 'hcube')
        idx = [1, 2, 4, 3];
    end
    
    % Plot solution and elements, as requested
    if plot_soln
        if plot_surf
            patch(ax, 'Vertices', [xdg0; udg0(:)']', 'Faces', e2vcg0(idx, :)', ...
                  'FaceVertexCData', udg0(:), 'FaceColor', 'interp', ...
                  'EdgeColor', 'none', 'FaceAlpha', 1);
            xdg0_ = reshape(xdg0, [ndim, nv, nelem]);
            udg0_ = reshape(udg0, [nv, nelem]);
            for  e = 1:nelem
                plot3(xdg0_(1,[1,2],e), xdg0_(2,[1,2],e), udg0_([1,2],e), 'k-');
                plot3(xdg0_(1,[1,3],e), xdg0_(2,[1,3],e), udg0_([1,3],e), 'k-');
                plot3(xdg0_(1,[2,4],e), xdg0_(2,[2,4],e), udg0_([2,4],e), 'k-');
                plot3(xdg0_(1,[3,4],e), xdg0_(2,[3,4],e), udg0_([3,4],e), 'k-');
            end
        else
            patch(ax, 'Vertices', xdg0', 'Faces', e2vcg0(idx, :)', ...
                  'FaceVertexCData', udg0(:), 'FaceColor', 'interp', ...
                  'EdgeColor', 'none');
        end
    else
        patch(ax, 'Vertices', xdg0', 'Faces', e2vcg0(idx, :)', ...
              'FaceColor', [0.8, 1.0, 0.8], 'EdgeColor', 'none');
    end
    xlabel('x'); ylabel('y');
    
    % Plot element boundaries, if requested
    if plot_elem
        if porder == 1, nr = 2; else nr = 20; end
        r = linspace(msh.lfcnsp.geom.rk(1), msh.lfcnsp.geom.rk(end), nr);
        Qf = msh.lfcnsp.eval_basis_face(r);
        Qf = squeeze(Qf(:, 1, :, :));
        for e = 1:nelem
            for f = 1:nf
                 xy = xcg(:, e2vcg(:, e))*Qf(:, :, f);
                 if ismember(e2bnd(f, e), which_bnd)
                     plot(xy(1, :), xy(2, :), 'r-', 'linewidth', 2);
                 else
                     plot(xy(1, :), xy(2, :), 'k-');
                 end
            end
        end
    end
    
    if plot_elem_num
        for e = 1:nelem
            xy = mean(xcg(:, e2vcg(:, e)), 2);
            text(xy(1), xy(2), num2str(e));
        end
    end
    
    % Plot nodes, if requested
    if plot_nodes, plot(ax, xcg(1, :), xcg(2, :), 'b.', 'markersize', 20); end

elseif ndim == 3
    
    warning('High-order plotting not available for 3D.');
    
    % Extract index that will extract only vertices of polygon
    M = reshape(1:(porder+1)^2, porder+1, porder+1);
    if strcmp(msh.etype, 'simp')
        n = (porder+1)*(porder+2)/2;
        idx = [M(1, 1), M(end, 1), n];
    elseif strcmp(msh.etype, 'hcube')
        idx = [M(1, 1), M(end, 1), M(end, end), M(1, end)];
    end
    
    nelem_surf = 0;
    for k=1:numel(which_bnd)
        nelem_surf = nelem_surf + sum(e2bnd(:)==which_bnd(k));
    end
    
    [nvf, nf] = size(f2n);
    e2vcg_face = zeros(nvf, nelem_surf);
    k = 0;
    for e=1:nelem
        for f=1:nf
            if ~ismember(e2bnd(f, e), which_bnd), continue; end
            k = k+1;
            e2vcg_face(:, k) = e2vcg(f2n(:, f), e);
        end
    end
    
    % Plot solution and elements, as requested
    if plot_soln
        prop = 'FaceVertexCData'; val = 'interp';
        patch(ax, 'Vertices', xcg', 'Faces', e2vcg_face(idx, :)', 'FaceVertexCData', udg(:), 'FaceColor', 'interp');
    else
        patch(ax, 'Vertices', xcg', 'Faces', e2vcg_face(idx, :)', 'FaceColor', [0.8, 1.0, 0.8]);
    end
    xlabel('x'); ylabel('y'); zlabel('z');
    
    % Plot nodes, if requested
    if plot_nodes
        xcg_surf = xcg(:, unique(e2vcg_face(:)));
        plot3(ax, xcg_surf(1, :), xcg_surf(2, :), xcg_surf(3, :), 'b.', 'markersize', 20);
    end
    
else
    error('Dimension not supported');
end
axis tight;
if ~plot_surf, axis equal; end

end