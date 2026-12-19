function kwave_pa_twopoint(outdir, opts)
%KWAVE_PA_TWOPOINT Photoacoustic channel data of single absorbers for the two-point test.
%
%   kwave_pa_twopoint('../data/kwave_pa')
%   kwave_pa_twopoint('../data/kwave_pa', struct('use_gpu', true))
%
% Prakash et al. (2024) compare reconstruction methods on photoacoustic (PA) sources imaged
% with an L7-4 linear array. Pulse-echo two-point tests in this repository disagree with their
% ranking (docs/validation.md, section 3.1); one untested difference is the source: a PA
% absorber emits once, broadband, and the wave travels one way. This script simulates that
% case with k-Wave (2-D, homogeneous water-like medium).
%
% It simulates ONE absorber per run, at depth z0 and lateral positions x = 0, dx, 2 dx, ...
% (on the grid). Wave propagation is linear and the array is symmetric about x = 0, so the
% pair (-x, +x) is the sum of the file for +x and the same file with its elements reversed.
% `usbf pa-twopoint` (C++) forms the pairs and finds the separation of a 19 % dip per method.
%
% Probe: 128 elements, 0.298 mm pitch, 0.25 mm element width (L7-4-like, as in
% fieldii_planewave.m). Each element is a line receiver (kWaveArray, off-grid, averaged over
% its width). The receive response is the same two-cycle Hann-weighted impulse at f0 as the
% Field II script; its centre is removed from t0 so that t = one-way time of flight.
%
% Output: one HDF5 file per position, layout of docs/DATA_FORMAT.md with /mode = 1
% (photoacoustic) and /phantom/point_x, /phantom/point_z = the absorber.
%
% Requires k-Wave 1.4 (kWaveGrid, kWaveArray, kspaceFirstOrder2D, makeDisc) on the path.

if nargin < 2, opts = struct(); end
o = defaults(opts);
if ~exist(outdir, 'dir'), mkdir(outdir); end

% Grid: x = depth (rows), y = lateral (columns), as in k-Wave's 2-D examples.
Nx = round(o.depth_extent / o.dx);
Ny = round(o.lateral_extent / o.dx);
Nx = Nx + mod(Nx, 2); Ny = Ny + mod(Ny, 2);
kgrid = kWaveGrid(Nx, o.dx, Ny, o.dx);
medium.sound_speed = o.c;
medium.density = 1000;
t_end = 1.15 * hypot(o.z0 + 2e-3, o.lateral_extent / 2) / o.c;
kgrid.makeTime(medium.sound_speed, o.cfl, t_end);
fs = 1 / kgrid.dt;

% Receiving array at depth x_arr (row 1 is reserved for the PML side).
x_arr = kgrid.x_vec(1) + o.array_offset;
elem_x = ((1:o.n_elem) - (o.n_elem + 1) / 2) * o.pitch;
karray = kWaveArray('BLITolerance', 0.05, 'UpsamplingRate', 10);
for e = 1:o.n_elem
    karray.addLineElement([x_arr, elem_x(e) - o.width / 2], [x_arr, elem_x(e) + o.width / 2]);
end
sensor.mask = karray.getArrayBinaryMask(kgrid);

% Receive impulse response (two cycles at f0, Hann weighted), as in fieldii_planewave.m.
t_imp = 0:1/fs:2/o.f0;
impulse = sin(2*pi*o.f0*t_imp) .* hann_local(numel(t_imp));
lag = (numel(impulse) - 1) / 2 / fs;

% Absorber row: depth z0 below the array.
ix0 = round((x_arr + o.z0 - kgrid.x_vec(1)) / o.dx) + 1;
z_true = kgrid.x_vec(ix0) - x_arr;
iy_centre = Ny / 2 + 1;                        % kgrid.y_vec(iy_centre) == 0
args = {'PMLInside', false, 'PMLSize', o.pml, 'PlotSim', false, 'DataCast', 'single'};
if o.use_gpu, args{end} = 'gpuArray-single'; end

for k = 0:o.n_pos - 1
    iy = iy_centre + k;
    x_true = kgrid.y_vec(iy);
    source.p0 = o.amplitude * makeDisc(Nx, Ny, ix0, iy, o.radius_px);
    tic;
    p = kspaceFirstOrder2D(kgrid, medium, source, sensor, args{:});
    p = gather(karray.combineSensorData(kgrid, p));   % [n_elem x n_t]
    rf = zeros(size(p, 1), size(p, 2) + numel(impulse) - 1, 'single');
    for e = 1:size(p, 1)
        rf(e, :) = single(conv(double(p(e, :)), impulse));
    end
    file = fullfile(outdir, sprintf('pa_x%04dum.h5', round(x_true * 1e6)));
    if exist(file, 'file'), delete(file); end
    write_h5(file, '/rf', rf.', 'single');      % MATLAB [n_samp n_elem] -> C [n_elem][n_samp]
    write_h5(file, '/mode', 1);
    write_h5(file, '/fs', fs);
    write_h5(file, '/c', o.c);
    write_h5(file, '/f0', o.f0);
    write_h5(file, '/pitch', o.pitch);
    write_h5(file, '/elem_x', elem_x);
    write_h5(file, '/angles', 0);
    write_h5(file, '/t0', -lag);                 % k-Wave records from t = 0 (p0 at t = 0)
    write_h5(file, '/phantom/point_x', x_true);
    write_h5(file, '/phantom/point_z', z_true);
    h5writeatt(file, '/', 'simulator', 'k-Wave');
    h5writeatt(file, '/', 'phantom', 'pa_single_absorber');
    h5writeatt(file, '/', 'dx', o.dx);
    h5writeatt(file, '/', 'radius_px', o.radius_px);
    fprintf('x = %+.3f mm, z = %.3f mm: %d samples at %.1f MHz, %.1f s -> %s\n', ...
        x_true * 1e3, z_true * 1e3, size(rf, 2), fs / 1e6, toc, file);
end
end

% -------------------------------------------------------------------------------------------
function o = defaults(o)
% dx = 50 um keeps 15 MHz (c / 2 dx) on the grid, three times the 5.2 MHz centre frequency.
% Positions 0, 50, ..., 600 um give pair separations 0.1 ... 1.2 mm in 0.1 mm steps.
d = struct('f0', 5.208e6, 'c', 1540, 'n_elem', 128, 'pitch', 0.298e-3, 'width', 0.25e-3, ...
    'z0', 27.5e-3, 'dx', 50e-6, 'cfl', 0.3, 'pml', 20, 'depth_extent', 32e-3, ...
    'lateral_extent', 44e-3, 'array_offset', 0.5e-3, 'radius_px', 1, 'amplitude', 1, ...
    'n_pos', 13, 'use_gpu', false);
f = fieldnames(d);
for i = 1:numel(f)
    if ~isfield(o, f{i}), o.(f{i}) = d.(f{i}); end
end
end

function write_h5(file, name, data, type)
if nargin < 4, type = 'double'; end
sz = size(data);
if isvector(data), sz = numel(data); end
h5create(file, name, sz, 'Datatype', type);
h5write(file, name, cast(data, type));
end

function w = hann_local(n)
w = 0.5 * (1 - cos(2 * pi * (1:n) / (n + 1)));
end
