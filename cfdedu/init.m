function init()
%INIT Add all FEdu subdirectories to MATLAB path.

% Platform independent delimiter
dlm = '/'; if ispc, dlm='\'; end

% Add path to 'add_subdirs_to_path'
addpath(['.',dlm,'_util']);

% Add all mCaMOpde directories
add_subdirs_to_path(['.',dlm])

end