function add_subdirs_to_path(base_dir)
%ADD_SUBDIRS_TO_PATH Add relevant subdirectories to MATLAB path
%
%Input argument
%--------------
%  BASE_DIR : string : Relative path to base directory

% Get list of all mCaMOpde subdirectories
dlm0 = ':'; if ispc, dlm0 = ';'; end
if exist('split', 'builtin')
    fldr = split(genpath(base_dire), dlm0);
else
    s = genpath(base_dir);
    idx = [0, find(s == dlm0)];
    for k = 1:numel(idx)-1
        fldr{k} = s(idx(k)+1:idx(k+1)-1);
    end
end

% Add all relevant subdirectories from mCaMOpde
for k = 1:numel(fldr)
    if isempty(fldr{k}), continue; end
    if ~isempty(strfind(fldr{k}, '__')), continue; end
    if ~isempty(strfind(fldr{k}, '_old')), continue; end
    if ~isempty(strfind(fldr{k}, '_arch')), continue; end
    if ~isempty(strfind(fldr{k}, '_todo')), continue; end
    if ~isempty(strfind(fldr{k}, '_tests')), continue; end
    if ~isempty(strfind(fldr{k}, '.git')), continue; end
    fldr0 = fldr{k};
    dlm = '/'; if ispc, dlm = '\'; end
    addpath([pwd, dlm, fldr0]);
end

end
