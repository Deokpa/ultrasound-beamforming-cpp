% RUN_FIELDII  Generate every Field II dataset used in the study into ../data/.
%
%   matlab -batch "run('matlab/run_fieldii.m')"          (from the repository root)
%
% Set the environment variable FIELD_II_PATH if Field II is not already on the MATLAB path.

here = fileparts(mfilename('fullpath'));
addpath(here);
fp = getenv('FIELD_II_PATH');
if ~isempty(fp), addpath(fp); end
if exist('field_init', 'file') ~= 2 && exist('field_init', 'file') ~= 3
    error('Field II not found: add it to the MATLAB path or set FIELD_II_PATH');
end

out = fullfile(here, '..', 'data');
if ~exist(out, 'dir'), mkdir(out); end

fieldii_planewave('points', fullfile(out, 'fieldii_points.h5'));
fieldii_planewave('cyst',   fullfile(out, 'fieldii_cyst.h5'));
fprintf('done\n');
