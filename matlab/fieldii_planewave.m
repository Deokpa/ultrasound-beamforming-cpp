function fieldii_planewave(phantom, outfile, opts)
%FIELDII_PLANEWAVE Simulate plane-wave RF channel data with Field II and save it for usbf.
%
%   fieldii_planewave('points', '../data/fieldii_points.h5')
%   fieldii_planewave('cyst',   '../data/fieldii_cyst.h5')
%   fieldii_planewave('sparrow','../data/fieldii_sparrow.h5', struct('separation', 0.3e-3))
%
% Probe parameters mimic the Philips L7-4 used by Prakash et al. (2024): 128 elements,
% 0.298 mm pitch, 5.2 MHz. Steered plane waves follow Perrot et al. (2021): every element
% fires with delay (x_i sin(theta) + L/2 |sin(theta)|)/c, so t = 0 is the first firing.
% The output follows docs/DATA_FORMAT.md (HDF5, read by usbf::io::read_acquisition).
%
% Requires Field II (field_init, xdc_*, calc_scat_multi) on the MATLAB path. No toolboxes.

if nargin < 3, opts = struct(); end
o = defaults(opts);

field_init(0);
set_field('fs', o.fs_sim);
set_field('c', o.c);
set_field('use_rectangles', 1);

kerf = o.pitch - o.width;
tx = xdc_linear_array(o.n_elem, o.width, o.height, kerf, 1, 10, [0 0 o.elev_focus]);
rx = xdc_linear_array(o.n_elem, o.width, o.height, kerf, 1, 10, [0 0 o.elev_focus]);

% Two-cycle Hann-weighted impulse response and one-cycle excitation (Field II examples).
t_imp = 0:1/o.fs_sim:2/o.f0;
impulse = sin(2*pi*o.f0*t_imp) .* hann_local(numel(t_imp));
excitation = sin(2*pi*o.f0*(0:1/o.fs_sim:1/o.f0));
xdc_impulse(tx, impulse);
xdc_impulse(rx, impulse);
xdc_excitation(tx, excitation);
% Centre of the two-way pulse: delay to remove so that t = time of flight.
lag = (numel(conv(conv(impulse, impulse), excitation)) - 1) / 2 / o.fs_sim;

xdc_apodization(tx, 0, ones(1, o.n_elem));
xdc_apodization(rx, 0, ones(1, o.n_elem));
xdc_focus_times(rx, 0, zeros(1, o.n_elem));

elem_x = ((1:o.n_elem) - (o.n_elem + 1) / 2) * o.pitch;
L = elem_x(end) - elem_x(1);

[pos, amp, ph] = make_phantom(phantom, o);
fprintf('%s: %d scatterers, %d angles\n', phantom, size(pos, 1), numel(o.angles_deg));

n_tx = numel(o.angles_deg);
chans = cell(1, n_tx);
t0 = zeros(1, n_tx);
for k = 1:n_tx
    th = o.angles_deg(k) * pi / 180;
    delays = (elem_x * sin(th) + L/2 * abs(sin(th))) / o.c;
    xdc_times_focus(tx, 0, delays);
    tic;
    [v, t_start] = calc_scat_multi(tx, rx, pos, amp);
    v = v(1:o.decimate:end, :);              % 100 MHz -> 50 MHz (signal band < 10 MHz)
    chans{k} = single(v);
    t0(k) = t_start - lag;
    fprintf('  angle %+5.1f deg: %d samples, %.1f s\n', o.angles_deg(k), size(v, 1), toc);
end
xdc_free(tx); xdc_free(rx);
field_end;

% Common sample count; each transmit keeps its own t0.
n_samp = max(cellfun(@(v) size(v, 1), chans));
rf = zeros(n_samp, o.n_elem, n_tx, 'single');     % HDF5 (C order): [tx][elem][samp]
for k = 1:n_tx
    rf(1:size(chans{k}, 1), :, k) = chans{k};
end
rf = rf / max(abs(rf(:)));

if isfinite(o.snr_db)
    rng(o.seed + 101);
    p = mean(rf(:).^2);
    rf = rf + single(sqrt(p / 10^(o.snr_db / 10)) * randn(size(rf)));
end

if exist(outfile, 'file'), delete(outfile); end
write_h5(outfile, '/rf', rf, 'single');
write_h5(outfile, '/mode', 0);
write_h5(outfile, '/fs', o.fs_sim / o.decimate);
write_h5(outfile, '/c', o.c);
write_h5(outfile, '/f0', o.f0);
write_h5(outfile, '/pitch', o.pitch);
write_h5(outfile, '/elem_x', elem_x);
write_h5(outfile, '/angles', o.angles_deg * pi / 180);
write_h5(outfile, '/t0', t0);
f = fieldnames(ph);
for i = 1:numel(f)
    if ~isempty(ph.(f{i})), write_h5(outfile, ['/phantom/' f{i}], ph.(f{i})); end
end
h5writeatt(outfile, '/', 'simulator', 'Field II');
h5writeatt(outfile, '/', 'phantom', phantom);
fprintf('saved %s\n', outfile);
end

% -------------------------------------------------------------------------------------------
function o = defaults(o)
d = struct('f0', 5.208e6, 'fs_sim', 100e6, 'decimate', 2, 'c', 1540, 'n_elem', 128, ...
    'pitch', 0.298e-3, 'width', 0.25e-3, 'height', 7e-3, 'elev_focus', 25e-3, ...
    'angles_deg', -10:2:10, 'snr_db', Inf, 'seed', 1, 'separation', 0.3e-3, ...
    'speckle_density', 10);                 % scatterers per mm^3
f = fieldnames(d);
for i = 1:numel(f)
    if ~isfield(o, f{i}), o.(f{i}) = d.(f{i}); end
end
end

function [pos, amp, ph] = make_phantom(name, o)
ph = struct('point_x', [], 'point_z', [], 'cyst_x', [], 'cyst_z', [], 'cyst_r', []);
switch name
    case 'points'
        % Axial column at x = 0 plus a lateral row at 25 mm (same layout as `usbf simulate`).
        z = (10:5:40) * 1e-3;
        ph.point_x = [zeros(size(z)), [-10 -5 5 10] * 1e-3];
        ph.point_z = [z, 25e-3 * ones(1, 4)];
        pos = [ph.point_x(:), zeros(numel(ph.point_x), 1), ph.point_z(:)];
        amp = ones(numel(ph.point_x), 1);
    case 'sparrow'
        % Two points separated laterally at 27.5 mm depth (Prakash et al., Section 2.6).
        ph.point_x = [-0.5 0.5] * o.separation;
        ph.point_z = [27.5e-3 27.5e-3];
        pos = [ph.point_x(:), zeros(2, 1), ph.point_z(:)];
        amp = ones(2, 1);
    case 'cyst'
        % Speckle with two anechoic cysts (r = 3 mm) at 15 and 30 mm.
        rng(o.seed);
        ph.cyst_x = [0 0];
        ph.cyst_z = [15e-3 30e-3];
        ph.cyst_r = [3e-3 3e-3];
        x = [-12e-3 12e-3]; y = [-2.5e-3 2.5e-3]; z = [8e-3 38e-3];
        n = round(diff(x) * diff(y) * diff(z) * 1e9 * o.speckle_density);
        pos = [x(1) + diff(x) * rand(n, 1), y(1) + diff(y) * rand(n, 1), z(1) + diff(z) * rand(n, 1)];
        amp = randn(n, 1);
        inside = false(n, 1);
        for k = 1:numel(ph.cyst_x)
            inside = inside | hypot(pos(:, 1) - ph.cyst_x(k), pos(:, 3) - ph.cyst_z(k)) < ph.cyst_r(k);
        end
        pos = pos(~inside, :);
        amp = amp(~inside);
    otherwise
        error('unknown phantom "%s"', name);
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
