#!/usr/bin/env python3
"""Independent checks of the C++ DAS on the Field II point data (no code shared with src/).

1. A separate NumPy DAS (float64, written from the Field II simulation geometry in
   matlab/fieldii_planewave.m, not from src/) on small grids around every point target.
2. Theory for the lateral PSF: two-way effective aperture (11 plane waves x Hann receive aperture
   at f-number 1.5), summed over the measured echo spectrum.
3. Theory for the axial PSF: -6 dB width of the envelope of the raw two-way pulse (one channel,
   before beamforming) x c/2.
4. Position error of the C++ image peaks against the true target positions.

    python3 scripts/validate/das_check.py --data data/fieldii_points.h5 \
        --images results/fieldii_points/images.h5 --metrics results/fieldii_points/metrics.json
"""
import argparse
import json

import h5py
import numpy as np
from scipy.signal import hilbert


def fwhm(profile, spacing):
    """-6 dB width around the maximum with linear interpolation."""
    p = np.asarray(profile, float)
    k = int(np.argmax(p))
    half = p[k] / 2.0
    i = k
    while i > 0 and p[i] > half:
        i -= 1
    j = k
    while j < len(p) - 1 and p[j] > half:
        j += 1
    if p[i] > half or p[j] > half:
        return np.nan
    left = i + (half - p[i]) / (p[i + 1] - p[i])
    right = j - 1 + (p[j - 1] - half) / (p[j - 1] - p[j])
    return (right - left) * spacing


def load(path):
    f = h5py.File(path, "r")
    d = {k: f[k][()] for k in ["rf", "elem_x", "angles", "t0", "fs", "c", "f0"]}
    d["px"] = f["phantom/point_x"][()]
    d["pz"] = f["phantom/point_z"][()]
    for k in ["fs", "c", "f0"]:
        d[k] = float(np.ravel(d[k])[0])
    return d


def numpy_das(d, xs, zs, fnum=1.5):
    """Plain DAS, float64. Transmit: steered plane wave fired with delays
    (x_i sin th + L/2 |sin th|)/c (Field II script); receive: straight ray; Hann receive window
    over the f-number aperture; linear interpolation."""
    rf, ex, c, fs = d["rf"].astype(np.float64), d["elem_x"], d["c"], d["fs"]
    L = ex[-1] - ex[0]
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    out = np.zeros_like(X)
    for t, th in enumerate(d["angles"]):
        t_tx = (X * np.sin(th) + Z * np.cos(th) + 0.5 * L * abs(np.sin(th))) / c
        for e, xe in enumerate(ex):
            half = np.maximum(Z / (2 * fnum), d["pitch"])
            u = (xe - X) / half
            w = np.where(np.abs(u) <= 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)
            if not w.any():
                continue
            idx = (t_tx + np.hypot(X - xe, Z) / c - d["t0"][t]) * fs
            i0 = np.floor(idx).astype(int)
            ok = (i0 >= 0) & (i0 < rf.shape[2] - 1)
            i0c = np.clip(i0, 0, rf.shape[2] - 2)
            fr = idx - i0
            ch = rf[t, e]
            v = ch[i0c] + fr * (ch[i0c + 1] - ch[i0c])
            out += np.where(ok, w * v, 0.0)
    return out


def theory_lateral(d, z, fnum=1.5, n_x=801, span=3e-3):
    """Two-way lateral PSF at depth z from the effective aperture, summed over the spectrum of
    the measured echo (coherent at the focal depth)."""
    c, ex = d["c"], d["elem_x"]
    # Echo spectrum: centre element, 0 degree transmit, window around the 25 mm target.
    t0i = int(np.argmin(np.abs(d["angles"])))
    ch = d["rf"][t0i, len(ex) // 2].astype(float)
    spec = np.abs(np.fft.rfft(ch * np.hanning(len(ch))))
    freqs = np.fft.rfftfreq(len(ch), 1 / d["fs"])
    keep = spec > spec.max() * 0.1
    freqs, spec = freqs[keep], spec[keep]
    half = max(z / (2 * fnum), d["pitch"])
    u = ex / half
    w = np.where(np.abs(u) <= 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)
    sin_rx = -ex / np.hypot(ex, z)
    xs = np.linspace(-span, span, n_x)
    total = np.zeros(n_x, complex)
    for f, a in zip(freqs, spec):
        k = 2 * np.pi * f / c
        tx = np.exp(1j * k * np.outer(xs, np.sin(d["angles"]))).sum(axis=1)
        rx = (np.exp(1j * k * np.outer(xs, sin_rx)) * w).sum(axis=1)
        total += a * tx * rx
    p = np.abs(total)
    return fwhm(p, xs[1] - xs[0])


def overlapping(d, x0, z0):
    """True if another target's echo reaches the element above (x0, z0) within 1 us of its own
    (0 degree transmit): the raw pulse width is then not measurable."""
    e = int(np.argmin(np.abs(d["elem_x"] - x0)))
    t = lambda x, z: (z + np.hypot(x - d["elem_x"][e], z)) / d["c"]
    return any(abs(t(x, z) - t(x0, z0)) < 1e-6 for x, z in zip(d["px"], d["pz"]) if (x, z) != (x0, z0))


def theory_axial(d, x0, z0):
    """-6 dB envelope width of the raw two-way echo of the target (before beamforming), as depth:
    the element nearest above the target, 0 degree transmit, window around the expected arrival."""
    t0i = int(np.argmin(np.abs(d["angles"])))
    e = int(np.argmin(np.abs(d["elem_x"] - x0)))
    ch = d["rf"][t0i, e].astype(float)
    L = d["elem_x"][-1] - d["elem_x"][0]
    t_arr = (z0 + np.hypot(x0 - d["elem_x"][e], z0)) / d["c"] - d["t0"][t0i]
    k0 = int(round(t_arr * d["fs"]))
    lo, hi = max(0, k0 - 200), min(len(ch), k0 + 200)
    env = np.abs(hilbert(ch[lo:hi]))
    k = int(np.argmax(env))
    seg = env[max(0, k - 40): k + 40]
    up = 10
    fine = np.interp(np.linspace(0, len(seg) - 1, len(seg) * up), np.arange(len(seg)), seg)
    return fwhm(fine, 1 / (d["fs"] * up)) * d["c"] / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fieldii_points.h5")
    ap.add_argument("--images", default="results/fieldii_points/images.h5")
    ap.add_argument("--metrics", default="results/fieldii_points/metrics.json")
    ap.add_argument("--json", default=None, help="write results here")
    a = ap.parse_args()
    d = load(a.data)
    d["pitch"] = float(np.ravel(h5py.File(a.data, "r")["pitch"][()])[0])
    lam = d["c"] / d["f0"]
    cpp = json.load(open(a.metrics))["methods"]["das"]["points"]
    img = h5py.File(a.images, "r")
    gx, gz, genv = img["x"][()], img["z"][()], img["das/env"][()]

    rows = []
    for i, (x0, z0) in enumerate(zip(d["px"], d["pz"])):
        xs = x0 + np.arange(-2.5e-3, 2.5e-3 + 1e-9, lam / 10)
        zs = z0 + np.arange(-1.0e-3, 1.0e-3 + 1e-9, lam / 32)
        rf = numpy_das(d, xs, zs)
        env = np.abs(hilbert(rf, axis=1))
        kx, kz = np.unravel_index(np.argmax(env), env.shape)
        lat = fwhm(env[:, kz], xs[1] - xs[0])
        ax = fwhm(env[kx, :], zs[1] - zs[0])
        # C++ image peak near the target.
        mx = np.abs(gx - x0) <= 1e-3
        mz = np.abs(gz - z0) <= 1e-3
        sub = genv[np.ix_(mx, mz)]
        jx, jz = np.unravel_index(np.argmax(sub), sub.shape)
        cx, cz = gx[mx][jx], gz[mz][jz]
        rows.append({
            "x_mm": x0 * 1e3, "z_mm": z0 * 1e3,
            "lat_numpy_mm": lat * 1e3, "lat_cpp_mm": cpp[i]["fwhm_lat_mm"],
            "lat_theory_mm": theory_lateral(d, z0) * 1e3,
            "ax_numpy_mm": ax * 1e3, "ax_cpp_mm": cpp[i]["fwhm_ax_mm"], "ax_theory_mm": np.nan if overlapping(d, x0, z0) else theory_axial(d, x0, z0) * 1e3,
            "peak_err_x_um": (cx - x0) * 1e6, "peak_err_z_um": (cz - z0) * 1e6,
            "numpy_peak_err_z_um": (zs[kz] - z0) * 1e6,
        })
    hdr = ("target", "lat C++", "lat NumPy", "lat theory", "ax C++", "ax NumPy", "ax pulse", "peak dx", "peak dz")
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        print(f"| ({r['x_mm']:.0f}, {r['z_mm']:.0f}) mm | {r['lat_cpp_mm']:.3f} | {r['lat_numpy_mm']:.3f} | "
              f"{r['lat_theory_mm']:.3f} | {r['ax_cpp_mm']:.3f} | {r['ax_numpy_mm']:.3f} | {'overlap' if np.isnan(r['ax_theory_mm']) else format(r['ax_theory_mm'], '.3f')} | "
              f"{r['peak_err_x_um']:+.0f} µm | {r['peak_err_z_um']:+.0f} µm |")
    m = lambda k: np.nanmean([r[k] for r in rows])
    print(f"| mean | {m('lat_cpp_mm'):.3f} | {m('lat_numpy_mm'):.3f} | {m('lat_theory_mm'):.3f} | "
          f"{m('ax_cpp_mm'):.3f} | {m('ax_numpy_mm'):.3f} | {m('ax_theory_mm'):.3f} | | |")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
