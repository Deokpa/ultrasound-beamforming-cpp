#!/usr/bin/env python3
"""Independent NumPy implementation of universal back-projection (UBP) for photoacoustic data
(M. Xu, L. V. Wang, Phys. Rev. E 71, 016706, 2005, doi:10.1103/PhysRevE.71.016706), compared
with the C++ ubp_reconstruct() image ("ubp", or "bp" without the t dp/dt filter).

Written from the paper's equations, not from src/ubp.cpp:
  b(r0, t) = 2 p - 2 t dp/dt         (numpy.gradient in time, t from the laser shot)
  p0(r) = sum_e b(r_e, |r - r_e| / c) dOmega_e / sum_e dOmega_e,  dOmega_e = z / |r - r_e|^3
with numpy.interp for the fractional delays, in float64. The C++ image keeps the RF and its
envelope is a Hilbert transform along z (usbf run), so the same is done here.

    ./build/usbf simulate --phantom points --mode pa --out data/pa_points.h5
    ./build/usbf run --in data/pa_points.h5 --out results/pa_points --methods das,ubp,bp
    python3 scripts/validate/ubp_check.py --data data/pa_points.h5 --images results/pa_points/images.h5
"""
import argparse

import h5py
import numpy as np
from scipy.signal import hilbert

from das_check import fwhm, load


def ubp_numpy(d, xs, zs, derivative=True):
    rf, ex, c, fs = d["rf"].astype(np.float64), d["elem_x"], d["c"], d["fs"]
    if rf.ndim == 2:                                      # k-Wave files: one shot, [element][sample]
        rf = rf[None]
    t0 = np.ravel(d["t0"])
    ntx, ne, ns = rf.shape
    out = np.zeros((len(xs), len(zs)))
    omega = np.zeros_like(out)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    for t in range(ntx):
        tt = t0[t] + np.arange(ns) / fs
        for e in range(ne):
            p = rf[t, e]
            b = 2 * p - 2 * tt * np.gradient(p, 1 / fs) if derivative else 2 * p
            R = np.hypot(X - ex[e], Z)
            w = Z / R**3
            if t == 0:
                omega += w
            # numpy.interp clamps outside the record; mask those samples to 0 as the C++ code does.
            tau = R / c
            v = np.interp(tau, tt, b)
            v[(tau < tt[0]) | (tau >= tt[-1])] = 0.0
            out += w * v
    return out / omega


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pa_points.h5")
    ap.add_argument("--images", default="results/pa_points/images.h5")
    ap.add_argument("--method", default="ubp", help="ubp, or bp (no t dp/dt filter)")
    a = ap.parse_args()
    d = load(a.data)
    img = h5py.File(a.images, "r")
    gx, gz = img["x"][()], img["z"][()]
    cpp = img[a.method + "/env"][()].astype(float)
    lat_c, lat_n, diffs, dpos = [], [], [], []
    for x0, z0 in zip(d["px"], d["pz"]):
        mx = np.nonzero(np.abs(gx - x0) <= 1.0e-3)[0]
        mz = np.nonzero(np.abs(gz - z0) <= 0.5e-3)[0]
        # Wider depth window for the NumPy RF so the Hilbert transform has the same context.
        mzw = np.nonzero(np.abs(gz - z0) <= 2.0e-3)[0]
        rf_n = ubp_numpy(d, gx[mx], gz[mzw], a.method == "ubp")
        env_n = np.abs(hilbert(rf_n, axis=1))
        keep = np.isin(mzw, mz)
        a_n = env_n[:, keep]; a_n = a_n / a_n.max()
        a_c = cpp[np.ix_(mx, mz)]; a_c = a_c / a_c.max()
        diffs.append(20 * np.log10(np.abs(a_c - a_n).max()))
        ic, kc = np.unravel_index(np.argmax(a_c), a_c.shape)
        i_n, k_n = np.unravel_index(np.argmax(a_n), a_n.shape)
        lat_c.append(fwhm(a_c[:, kc], gx[1] - gx[0]))
        lat_n.append(fwhm(a_n[:, k_n], gx[1] - gx[0]))
        dpos.append(np.hypot(gx[mx[ic]] - x0, gz[mz[kc]] - z0))
    print(f"{a.method}: lateral FWHM C++ {np.nanmean(lat_c) * 1e3:.3f} mm, NumPy {np.nanmean(lat_n) * 1e3:.3f} mm")
    print(f"largest |C++ - NumPy| (normalized envelope) within +-1 mm x +-0.5 mm of each target: "
          f"{max(diffs):.1f} dB (median {np.median(diffs):.1f} dB)")
    print(f"peak position vs true: max {max(dpos) * 1e6:.0f} um")


if __name__ == "__main__":
    main()
