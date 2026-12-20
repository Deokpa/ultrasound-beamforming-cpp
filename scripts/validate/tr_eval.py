#!/usr/bin/env python3
"""Metrics of the k-Wave time-reversal (TR) images, defined as `usbf pa-twopoint` and `usbf noise`.

Time reversal (Prakash et al. 2024, eq. 13) needs a full-wave solver, so the images come from
matlab/kwave_pa_tr.m (k-Wave) and not from the C++ library. This script measures them with the
same definitions as the C++ commands (src/metrics.cpp and apps/usbf.cpp), ported line by line:

* two-point test: pair image = image + its mirror about x = 0 (TR is linear and the array is
  symmetric, as for `usbf pa-twopoint`); lateral profile = envelope maximum over +-lambda in
  depth per column; pair_dip; first separation with a dip above 19 %, interpolated linearly;
  number of local maxima above -6 dB (count_peaks); FWHM and lobe_dip of the single absorber;
* noise: image + sigma * noise_image, sigma = sqrt(P / 10^(SNR/10)) with P the mean square of
  the channel data (add_awgn); point gCNR (0.5 mm disc at the true position vs the 1.5-2.5 mm
  annulus, 256 log-amplitude bins), SBR (disc mean / annulus std around the peak) and FWHM.

The k-Wave field is sampled at 50 um; it is band-limited on that grid, so it is Fourier-upsampled
(x8 laterally, x4 axially) before the envelope (Hilbert transform along depth). The noise metrics
are then taken on the pixels of the `usbf noise` grid (lambda/3 by lambda/16, linear interpolation).

--check repeats the whole pipeline with back-projection without the filter ("bp", NumPy, from
ubp_check.py) computed on the same 50 um grid, and prints it next to the C++ values in
docs/results/kwave_pa_ubp.csv and noise_kwave_pa.csv. That tests the port and the upsampling.

    python3 scripts/validate/tr_eval.py --tr data/kwave_pa_tr --out docs/results/kwave_pa_tr
    python3 scripts/validate/tr_eval.py --check --data data/kwave_pa
"""
import argparse
import csv
import glob
import os
import re

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import hilbert, resample

from das_check import load
from ubp_check import ubp_numpy

C, F0 = 1540.0, 5.208e6
LAMBDA = C / F0                       # one-way wavelength (PA)
SNRS = [20, 10, 0, -10, -20, -30, -40]
HALF_APERTURE = 0.5 * 127 * 0.298e-3  # `usbf noise` grid: x from -L/2 in lambda/3, z from 5 mm in lambda/16
UP_X, UP_Z = 8, 4


# ---- metrics, ported from src/metrics.cpp --------------------------------------------------
def profile_width(v, peak, spacing, level=0.5):
    thr = v[peak] * level
    lo = hi = peak
    while lo > 0 and v[lo - 1] >= thr:
        lo -= 1
    while hi + 1 < len(v) and v[hi + 1] >= thr:
        hi += 1
    if lo == 0 or hi + 1 == len(v):
        return 0.0
    left = lo - (v[lo] - thr) / (v[lo] - v[lo - 1])
    right = hi + (v[hi] - thr) / (v[hi] - v[hi + 1])
    return (right - left) * spacing


def pair_dip(v, x, s):
    ax = np.abs(x)
    val = v[ax <= 0.25 * s]
    left = v[(ax > 0.25 * s) & (ax <= s) & (x < 0)]
    right = v[(ax > 0.25 * s) & (ax <= s) & (x >= 0)]
    if val.size == 0 or left.size == 0 or right.size == 0:
        return 0.0
    peak = min(left.max(), right.max())
    return max(0.0, 1.0 - val.min() / peak) if peak > 0 else 0.0


def lobe_dip(v, peak):
    lo = hi = peak
    while lo > 0 and v[lo - 1] >= 0.5 * v[peak]:
        lo -= 1
    while hi + 1 < len(v) and v[hi + 1] >= 0.5 * v[peak]:
        hi += 1
    seg = v[lo:hi + 1]
    lmax, rmax = np.maximum.accumulate(seg), np.maximum.accumulate(seg[::-1])[::-1]
    return float(np.max(1.0 - seg / np.minimum(lmax, rmax)))


def count_peaks(env, x, z, x0, x1, z0, z1, level=0.5):
    ix = np.nonzero((x >= x0) & (x <= x1))[0]
    iz = np.nonzero((z >= z0) & (z <= z1))[0]
    sub = env[np.ix_(iz, ix)]
    top = sub.max()
    n = 0
    for a, k in zip(*np.nonzero(sub > level * top)):
        i, j = iz[a], ix[k]
        nb = env[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
        n += int(env[i, j] >= nb.max())
    return n


def disc(env, x, z, xc, zc, r_in, r_out):
    X, Z = np.meshgrid(x, z)
    r = np.hypot(X - xc, Z - zc)
    return env[(r >= r_in) & (r <= r_out)]


def gcnr(a, b, bins=256):
    lo_v = 1e-12 * max(a.max(), b.max())
    ta, tb = np.log(np.maximum(a, lo_v)), np.log(np.maximum(b, lo_v))
    lo, hi = min(ta.min(), tb.min()), max(ta.max(), tb.max())
    ha = np.bincount(np.minimum(((ta - lo) / (hi - lo) * bins).astype(int), bins - 1), minlength=bins) / a.size
    hb = np.bincount(np.minimum(((tb - lo) / (hi - lo) * bins).astype(int), bins - 1), minlength=bins) / b.size
    return 1.0 - np.minimum(ha, hb).sum()


# ---- image handling --------------------------------------------------------------------------
def upsample(field, x, z):
    """Fourier upsampling of a band-limited field [n_z, n_x], then the envelope along depth."""
    f = resample(resample(field, len(x) * UP_X, axis=1), len(z) * UP_Z, axis=0)
    xs = x[0] + np.arange(len(x) * UP_X) * (x[1] - x[0]) / UP_X
    zs = z[0] + np.arange(len(z) * UP_Z) * (z[1] - z[0]) / UP_Z
    return np.abs(hilbert(f, axis=0)), xs, zs


def noise_grid(env, xs, zs):
    """Envelope resampled (linearly) onto the `usbf noise` grid, so that gCNR histograms and the
    FWHM use the same pixels as the C++ table."""
    gx = -HALF_APERTURE + np.arange(int(2 * HALF_APERTURE / (LAMBDA / 3) + 1e-9) + 1) * LAMBDA / 3
    gz = 5e-3 + np.arange(int(30e-3 / (LAMBDA / 16))) * LAMBDA / 16
    gx = gx[(gx >= xs[0]) & (gx <= xs[-1])]
    gz = gz[(gz >= zs[0]) & (gz <= zs[-1])]
    Z, X = np.meshgrid(gz, gx, indexing="ij")
    out = RegularGridInterpolator((zs, xs), env)(np.stack([Z.ravel(), X.ravel()], axis=1)).reshape(Z.shape)
    return out, gx, gz


def lateral_profile(env, x, z, z0, half):
    rows = np.abs(z - z0) <= LAMBDA
    cols = np.abs(x) <= half
    return env[rows][:, cols].max(axis=0), x[cols]


def crossing(seps, dips, level):
    for i, d in enumerate(dips):
        if d > level:
            if i == 0:
                return seps[0]
            return seps[i - 1] + (level - dips[i - 1]) / (d - dips[i - 1]) * (seps[i] - seps[i - 1])
    return float("nan")


def two_point(images, x, z):
    """images: list of (x_true, z_true, field [n_z, n_x]) sorted by x_true, first at x = 0."""
    x0, z0, f0 = images[0]
    env, xs, zs = upsample(f0, x, z)
    p1, xg = lateral_profile(env, xs, zs, z0, 1.5e-3)
    pk = int(np.argmax(p1))
    fw = profile_width(p1, pk, xg[1] - xg[0])
    self_dip = lobe_dip(p1, pk)
    rows = []
    for xt, zt, f in images[1:]:
        s = 2 * xt
        env, xs, zs = upsample(f + f[:, ::-1], x, z)
        p, xg = lateral_profile(env, xs, zs, z0, 1.5e-3 + s / 2)
        xr = xt + LAMBDA / 2
        peaks = count_peaks(env, xs, zs, -xr, xr, z0 - LAMBDA, z0 + LAMBDA)
        rows.append((s, pair_dip(p, xg, s), peaks))
    seps, dips = [r[0] for r in rows], [r[1] for r in rows]
    sparrow = crossing(seps, dips, 1e-3) if self_dip < 1e-3 else float("nan")
    return dict(fwhm=fw, self_dip=self_dip, sparrow=sparrow, d19=crossing(seps, dips, 0.19)), rows


def noise_rows(field, noise, x, z, xt, zt, power):
    out = []
    for snr in [float("inf")] + SNRS:
        seeds = range(len(noise)) if np.isfinite(snr) else [0]
        for k in seeds:
            f = field + (np.sqrt(power / 10 ** (snr / 10)) * noise[k] if np.isfinite(snr) else 0)
            env, xs, zs = noise_grid(*upsample(f, x, z))
            env = env / env.max()
            pg = gcnr(disc(env, xs, zs, xt, zt, -1, 0.5e-3), disc(env, xs, zs, xt, zt, 1.5e-3, 2.5e-3))
            # measure_psf: peak within +-1 mm, FWHM through it, found if peak > 2 x annulus mean.
            ix = np.nonzero(np.abs(xs - xt) <= 1e-3)[0]
            iz = np.nonzero(np.abs(zs - zt) <= 1e-3)[0]
            a, b = np.unravel_index(np.argmax(env[np.ix_(iz, ix)]), (len(iz), len(ix)))
            bz, bx = iz[a], ix[b]
            lat = profile_width(env[bz, :], bx, xs[1] - xs[0])
            ax = profile_width(env[:, bx], bz, zs[1] - zs[0])
            bg = disc(env, xs, zs, xs[bx], zs[bz], 1.5e-3, 2.5e-3)
            sig = disc(env, xs, zs, xs[bx], zs[bz], -1, 0.5e-3)
            found = lat > 0 and ax > 0 and bg.mean() * 2 <= sig.max()
            sbr = sig.mean() / bg.std(ddof=1) if found else float("nan")
            out.append(dict(snr_db="inf" if not np.isfinite(snr) else int(snr), seed=k, points_found=int(found),
                            fwhm_lat_mm=lat * 1e3 if found else "", fwhm_ax_mm=ax * 1e3 if found else "",
                            sbr=sbr if found else "", point_gcnr=pg))
    return out


def breakdown(rows, level=0.5):
    by = {}
    for r in rows:
        if r["snr_db"] != "inf":
            by.setdefault(r["snr_db"], []).append(r["point_gcnr"])
    prev = None
    for s in sorted(by, reverse=True):
        v = float(np.mean(by[s]))
        if v < level:
            return float("nan") if prev is None else prev[0] + (level - prev[1]) * (s - prev[0]) / (v - prev[1])
        prev = (s, v)
    return float("nan")


# ---- inputs ------------------------------------------------------------------------------------
def load_tr(folder):
    files = sorted(glob.glob(os.path.join(folder, "tr_x*um.h5")), key=lambda p: int(re.findall(r"(\d+)um", p)[0]))
    images, power = [], None
    for p in files:
        with h5py.File(p, "r") as f:
            x, z = f["x"][()].ravel(), f["z"][()].ravel()
            images.append((float(np.ravel(f["phantom/point_x"])[0]), float(np.ravel(f["phantom/point_z"])[0]),
                           f["image"][()].astype(np.float64)))
            power = float(np.ravel(f["rf_power"])[0]) if power is None else power
    with h5py.File(os.path.join(folder, "tr_noise.h5"), "r") as f:
        noise = [f[f"image_{k + 1}"][()].astype(np.float64) for k in range(int(np.ravel(f["n_noise"])[0]))]
    return images, noise, x, z, power


def load_bp(folder, n_noise=3):
    """BP (no filter, all elements) on the 50 um k-Wave grid, as a stand-in for the TR images."""
    files = sorted(glob.glob(os.path.join(folder, "pa_x*um.h5")), key=lambda p: int(re.findall(r"(\d+)um", p)[0]))
    x = np.arange(-120, 121) * 50e-6
    images, power, noise = [], None, []
    for p in files:
        d = load(p)
        z = d["pz"][0] + np.arange(-70, 71) * 50e-6
        images.append((float(d["px"][0]), float(d["pz"][0]), ubp_numpy(d, x, z, derivative=False).T))
        if power is None:
            power = float(np.mean(d["rf"].astype(np.float64) ** 2))
            rng = np.random.default_rng(1000)
            for _ in range(n_noise):
                dn = dict(d)
                dn["rf"] = rng.standard_normal(d["rf"].shape)
                noise.append(ubp_numpy(dn, x, z, derivative=False).T)
    return images, noise, x, z, power


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tr", help="folder with tr_x*um.h5 and tr_noise.h5 (matlab/kwave_pa_tr.m)")
    ap.add_argument("--out", default="docs/results/kwave_pa_tr")
    ap.add_argument("--check", action="store_true", help="run the pipeline on NumPy BP instead")
    ap.add_argument("--data", default="data/kwave_pa")
    a = ap.parse_args()
    images, noise, x, z, power = load_bp(a.data) if a.check else load_tr(a.tr)
    name = "bp (NumPy, 50 um grid)" if a.check else "tr"
    single, pairs = two_point(images, x, z)
    nrows = noise_rows(images[0][2], noise, x, z, images[0][0], images[0][1], power)
    clean = nrows[0]
    print(f"{name}: FWHM {single['fwhm'] * 1e3:.3f} mm, 19 % dip at {single['d19'] * 1e3:.3f} mm, "
          f"Sparrow {single['sparrow'] * 1e3:.3f} mm, SBR {clean['sbr']:.1f}, point gCNR {clean['point_gcnr']:.3f}, "
          f"gCNR < 0.5 at {breakdown(nrows):.1f} dB")
    print("  pairs (separation mm, dip, peaks): " + ", ".join(f"{s * 1e3:.1f}/{d:.3f}/{k}" for s, d, k in pairs))
    if a.check:
        print("  C++ bp (kwave_pa_ubp.csv, noise_kwave_pa.csv): FWHM 0.388 mm, 19 % dip at 0.436 mm, "
              "SBR 41.6, point gCNR 0.898, gCNR < 0.5 at -23.6 dB")
        return
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + "_twopoint.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "z_mm", "fwhm_lat_mm", "sparrow_mm", "dip19_mm", "single_target_lobe_dip"])
        w.writerow(["tr", f"{images[0][1] * 1e3:.4g}", f"{single['fwhm'] * 1e3:.6g}", f"{single['sparrow'] * 1e3:.6g}",
                    f"{single['d19'] * 1e3:.6g}", f"{single['self_dip']:.6g}"])
    with open(a.out + "_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "separation_mm", "dip", "peaks"])
        for s, d, k in pairs:
            w.writerow(["tr", f"{s * 1e3:.4g}", f"{d:.6g}", k])
    with open(a.out + "_noise.csv", "w", newline="") as f:
        keys = ["snr_db", "seed", "points_found", "fwhm_lat_mm", "fwhm_ax_mm", "sbr", "point_gcnr"]
        w = csv.DictWriter(f, fieldnames=["method"] + keys)
        w.writeheader()
        for r in nrows:
            w.writerow({"method": "tr", **{k: (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]) for k in keys}})
    print(f"wrote {a.out}_twopoint.csv, {a.out}_pairs.csv, {a.out}_noise.csv")


if __name__ == "__main__":
    main()
