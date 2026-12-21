function kwave_pa_tr(indir, outdir, opts)
%KWAVE_PA_TR Time-reversal (TR) reconstruction of the k-Wave photoacoustic absorber files.
%
%   kwave_pa_tr('../data/kwave_pa', '../data/kwave_pa_tr')
%   kwave_pa_tr('../data/kwave_pa', '../data/kwave_pa_tr', struct('use_gpu', true))
%
% Prakash et al. (2024) include time reversal (their eq. 13): the recorded signals are played
% back, reversed in time, from the element positions into the same medium, and the field at the
% end of the playback is the image. This needs a full-wave solver, so it is done here with
% k-Wave rather than in the C++ library.
%
% Input: the files written by kwave_pa_twopoint.m (pa_x0000um.h5 ... pa_x0600um.h5). The grid,
% medium and array are rebuilt with the same defaults. Each element replays its reversed signal
% as a distributed pressure source (kWaveArray.getDistributedSourceSignal); the time axis is the
% forward one, with the receive impulse's centre (t0 = -lag) removed, so the field is refocused
% at the last time step. The receive impulse stays in the data, as it does for every other method.
%
% TR is linear in the data, so noise is reconstructed separately: n_noise images of unit-variance
% white channel noise. An image at channel SNR s is image + sigma(s) * noise_image, with
% sigma(s) = sqrt(P / 10^(s/10)) and P the mean square of the input rf (the same definition as
% add_awgn in src/simulate.cpp). scripts/validate/tr_eval.py does that and the metrics.
%
% Output, one file per input plus tr_noise.h5, in outdir:
%   /image  [n_z x n_x] (C order) p_final in the crop, single
%   /x, /z  lateral and depth axes of the crop [m] (z from the array)
%   /rf_power  P of the input rf (noise file: absent)
%   /phantom/point_x, /phantom/point_z  copied from the input
%
% Requires k-Wave 1.4 on the path. scripts/kwave_pa_tr.py does the same with k-wave-python
% (no MATLAB or GPU needed); the images in docs/results/kwave_pa_tr_* were made with it.

if nargin < 3, opts = struct(); end
o = defaults(opts);
if ~exist(outdir, 'dir'), mkdir(outdir); end
files = dir(fullfile(indir, 'pa_x*um.h5'));
if isempty(files), error('no pa_x*um.h5 files in %s', indir); end

% Same grid, medium, time axis and array as kwave_pa_twopoint.m.
Nx = round(o.depth_extent / o.dx);
Ny = round(o.lateral_extent / o.dx);
Nx = Nx + mod(Nx, 2); Ny = Ny + mod(Ny, 2);
kgrid = kWaveGrid(Nx, o.dx, Ny, o.dx);
medium.sound_speed = o.c;
medium.density = 1000;
t_end = 1.15 * hypot(o.z0 + 2e-3, o.lateral_extent / 2) / o.c;
kgrid.makeTime(medium.sound_speed, o.cfl, t_end);
fs = 1 / kgrid.dt;
Nt = kgrid.Nt;

x_arr = kgrid.x_vec(1) + o.array_offset;
elem_x = ((1:o.n_elem) - (o.n_elem + 1) / 2) * o.pitch;
karray = kWaveArray('BLITolerance', 0.05, 'UpsamplingRate', 10);
for e = 1:o.n_elem
    karray.addLineElement([x_arr, elem_x(e) - o.width / 2], [x_arr, elem_x(e) + o.width / 2]);
end
source.p_mask = karray.getArrayBinaryMask(kgrid);
sensor.mask = ones(Nx, Ny);
sensor.record = {'p_final'};

% Crop: depth z_lo..z_hi below the array, lateral |x| <= x_half.
z_rows = kgrid.x_vec - x_arr;
rows = find(z_rows >= o.z_lo & z_rows <= o.z_hi);
cols = find(abs(kgrid.y_vec) <= o.x_half + 1e-12);
args = {'PMLInside', false, 'PMLSize', o.pml, 'PlotSim', false, 'DataCast', 'single'};
if o.use_gpu, args{end} = 'gpuArray-single'; end

for k = 1:numel(files)
    in = fullfile(indir, files(k).name);
    rf = double(h5read(in, '/rf'));                 % [n_samp x n_elem]
    if abs(h5read(in, '/fs') - fs) > 1e-6 * fs
        error('%s: fs %.6g differs from the rebuilt grid (%.6g)', in, h5read(in, '/fs'), fs);
    end
    % Forward time axis: t0 = -lag (receive impulse centre) is a half-integer number of samples,
    % so the data are resampled with a cubic spline (as scripts/kwave_pa_tr.py does).
    t_rf = h5read(in, '/t0') + (0:size(rf, 1) - 1).' / fs;
    sig = interp1(t_rf, rf, (0:Nt - 1).' / fs, 'spline', 0);
    tic;
    img = time_reverse(kgrid, medium, karray, source, sensor, sig, rows, cols, args);
    out = fullfile(outdir, strrep(files(k).name, 'pa_', 'tr_'));
    write_image(out, img, kgrid.y_vec(cols), z_rows(rows));
    write_h5(out, '/rf_power', mean(rf(:) .^ 2));
    write_h5(out, '/phantom/point_x', h5read(in, '/phantom/point_x'));
    write_h5(out, '/phantom/point_z', h5read(in, '/phantom/point_z'));
    fprintf('%s: %.1f s -> %s\n', files(k).name, toc, out);
end

% Noise images (unit-variance white channel noise; the same for every file).
out = fullfile(outdir, 'tr_noise.h5');
if exist(out, 'file'), delete(out); end
for s = 1:o.n_noise
    rng(1000 + s);
    sig = randn(Nt, o.n_elem);
    tic;
    img = time_reverse(kgrid, medium, karray, source, sensor, sig, rows, cols, args);
    write_h5(out, sprintf('/image_%d', s), img.', 'single');
    fprintf('noise %d: %.1f s\n', s, toc);
end
write_h5(out, '/x', kgrid.y_vec(cols));
write_h5(out, '/z', z_rows(rows));
write_h5(out, '/n_noise', o.n_noise);
end

% -------------------------------------------------------------------------------------------
function img = time_reverse(kgrid, medium, karray, source, sensor, sig, rows, cols, args)
% sig: [Nt x n_elem], forward time. Each element emits its signal reversed in time.
source.p = karray.getDistributedSourceSignal(kgrid, flipud(sig).');
p = kspaceFirstOrder2D(kgrid, medium, source, sensor, args{:});
p = gather(p.p_final);
img = single(p(rows, cols));                        % [n_z x n_x]
end

function write_image(file, img, x, z)
if exist(file, 'file'), delete(file); end
write_h5(file, '/image', img.', 'single');          % MATLAB [n_z n_x] -> C [n_z][n_x]
write_h5(file, '/x', x);
write_h5(file, '/z', z);
end

function o = defaults(o)
d = struct('f0', 5.208e6, 'c', 1540, 'n_elem', 128, 'pitch', 0.298e-3, 'width', 0.25e-3, ...
    'z0', 27.5e-3, 'dx', 50e-6, 'cfl', 0.3, 'pml', 20, 'depth_extent', 32e-3, ...
    'lateral_extent', 44e-3, 'array_offset', 0.5e-3, 'z_lo', 24e-3, 'z_hi', 31e-3, ...
    'x_half', 6e-3, 'n_noise', 3, 'use_gpu', false);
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
