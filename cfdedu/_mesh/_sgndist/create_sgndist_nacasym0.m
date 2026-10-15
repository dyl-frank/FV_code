function sgndist = create_sgndist_nacasym0(cfg)
%CREATE_SGNDIST_NACASYM0 Create signed distance function of NACA0012

% Define geometry configuration
if cfg == 0
    num = 12; circx = 0.5; circr = 2;
elseif cfg == 1
    num = 12; circx = 0.5; circr = 5;
elseif cfg == 2
    num = 12; circx = 0.5; circr = 10;
end

% Create signed distance function and refinement
a = 5*(num/100)*[0.2969,-0.1260,-0.3516,0.2843,-0.1036];
yfcn = @(x) a(1)*sqrt(x)+polyval([a(5:-1:2), 0], x);
fd = @(p) dintersect(drectangle(p,circx-circr,circx+circr,0,circr), ...
                   ddiff(dcircle(p,circx,0,circr), ...
                         (abs(p(:,2))-polyval([a(5:-1:2),0],p(:,1))).^2-a(1)^2*p(:,1)));

% Create parameters structure
pars = struct('num', num, 'circx', circx, 'circr', circr, 'yfcn', yfcn);

% Create signed distance function structure
sgndist = struct('fd', fd, 'pars', pars);

end