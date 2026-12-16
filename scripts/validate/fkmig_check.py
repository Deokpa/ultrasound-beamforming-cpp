#!/usr/bin/env python3
"""Independent NumPy implementation of Stolt's f-k migration for steered plane waves
(Garcia et al., IEEE TUFFC 60(9) 1853-1867, 2013, doi:10.1109/TUFFC.2013.2771), compared with
the C++ fk_migrate() image (results/fieldii_points/images.h5, method "fkmig").

Written from the equations, not from src/fkmig.cpp: numpy.fft, numpy.interp for the Stolt
mapping, and an exact inverse DFT along x evaluated at the image columns (the C++ code instead
zero-pads the kx spectrum and interpolates linearly). Also checks that the target positions
agree with DAS and reports lateral FWHM.

    ./build/usbf run --in data/fieldii_points.h5 --out results/fieldii_points --methods fkmig,das
    python3 scripts/validate/fkmig_check.py
"""
import argparse

import h5py
import numpy as np
from scipy.signal import hilbert

from das_check import fwhm, load


def fk_numpy(d, xs, zs, pitch, fnum=0.0):
    rf, ex, c, fs = d["rf"].astype(np.float64), d["elem_x"], d["c"], d["fs"]
    ntx, ne, ns = rf.shape
    nt = 1 << int(np.ceil(np.log2(2 * ns)))
    nxf = 1 << int(np.ceil(np.log2(2 * ne)))
    f = np.fft.rfftfreq(nt, 1 / fs)                       # Hz
    kx = np.fft.fftfreq(nxf, pitch)                       # cycles / m
    L = ex[-1] - ex[0]
    dz = c / (2 * fs)
    zt = np.arange(nt) * dz                               # depth of each output sample, z = c t / 2
    nrow = int(zs.max() / dz) + 3
    img = np.zeros((len(xs), nrow), complex)
    for t, th in enumerate(d["angles"]):
        s, co = np.sin(th), np.cos(th)
        v = c / np.sqrt(1 + co + s * s)                   # ERM velocity
        beta = (1 + co) ** 1.5 / (1 + co + s * s)         # ERM depth = beta z
        gamma = s / (2 - co)                              # apex shift = gamma z
        tau = d["t0"][t] - 0.5 * L * abs(s) / c           # time origin: wavefront through x = 0
        R = np.fft.rfft(rf[t], nt, axis=1)                # [e, f]
        R *= np.exp(2j * np.pi * f[None, :] * (ex[:, None] * s / c - tau))
        S = np.fft.fft(R, nxf, axis=0)                    # [kx, f]
        kz = 2 * f / (beta * c)
        M = np.zeros((nxf, nt), complex)
        for j in range(nxf):
            fkz = v * np.sqrt(kx[j] ** 2 + kz ** 2)
            val = np.interp(fkz, f, S[j].real, right=0) + 1j * np.interp(fkz, f, S[j].imag, right=0)
            jac = np.divide(f, fkz, out=np.zeros_like(f), where=fkz > 0)
            w = np.ones_like(f)
            if fnum > 0:  # Hann receive-angle window: phi = 2 atan(kx c / 2f) - theta, u = 2 f# tan(phi)
                phi = 2 * np.arctan(np.divide(kx[j] * c, 2 * f, out=np.zeros_like(f), where=f > 0)) - th
                u = 2 * fnum * np.tan(phi)
                w = np.where((np.abs(phi) < np.pi / 2) & (np.abs(u) <= 1), np.cos(np.pi / 2 * u) ** 2, 0.0)
            M[j, : len(f)] = 2 * val * jac * w * (f > 0)
        m = np.fft.ifft(M, axis=1)[:, :nrow]              # [kx, z], analytic in z
        m *= np.exp(2j * np.pi * kx[:, None] * gamma * zt[None, :nrow])
        # exact inverse DFT along x at the image columns (x measured from the first element)
        E = np.exp(2j * np.pi * np.outer(xs - ex[0], kx)) / nxf   # [x, kx]
        img += E @ m
    # linear interpolation in depth onto the grid
    out = np.empty((len(xs), len(zs)), complex)
    for i in range(len(xs)):
        out[i] = np.interp(zs, zt[:nrow], img[i].real) + 1j * np.interp(zs, zt[:nrow], img[i].imag)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fieldii_points.h5")
    ap.add_argument("--images", default="results/fieldii_points/images.h5")
    ap.add_argument("--method", default="fkmig", help="fkmig, or fkmig_apod (then give --fnum)")
    ap.add_argument("--fnum", type=float, default=0.0)
    a = ap.parse_args()
    d = load(a.data)
    pitch = float(np.ravel(h5py.File(a.data, "r")["pitch"][()])[0])
    img = h5py.File(a.images, "r")
    gx, gz = img["x"][()], img["z"][()]
    cpp = img[a.method + "/env"][()].astype(float)
    das = img["das/env"][()].astype(float) if "das" in img else None
    # The C++ image keeps the real part and its envelope comes from a Hilbert transform along z
    # (usbf run), so the same is done here. The modulus of the analytic f-k image itself differs
    # from that by up to about -31 dB near the wires (printed below).
    analytic = fk_numpy(d, gx, gz, pitch, a.fnum)
    npy = np.abs(hilbert(analytic.real, axis=1))
    alt = np.abs(analytic)
    lat_c, lat_n, diffs, diffs_alt, dpos, dpos_das = [], [], [], [], [], []
    for x0, z0 in zip(d["px"], d["pz"]):
        mx = np.nonzero(np.abs(gx - x0) <= 1.0e-3)[0]
        mz = np.nonzero(np.abs(gz - z0) <= 0.5e-3)[0]
        a_c = cpp[np.ix_(mx, mz)]; a_c = a_c / a_c.max()
        a_n = npy[np.ix_(mx, mz)]; a_n = a_n / a_n.max()
        diffs.append(20 * np.log10(np.abs(a_c - a_n).max()))
        a_a = alt[np.ix_(mx, mz)]
        diffs_alt.append(20 * np.log10(np.abs(a_c - a_a / a_a.max()).max()))
        ic, kc = np.unravel_index(np.argmax(a_c), a_c.shape)
        i_n, k_n = np.unravel_index(np.argmax(a_n), a_n.shape)
        lat_c.append(fwhm(a_c[:, kc], gx[1] - gx[0]))
        lat_n.append(fwhm(a_n[:, k_n], gx[1] - gx[0]))
        dpos.append(np.hypot(gx[mx[ic]] - x0, gz[mz[kc]] - z0))
        if das is not None:
            a_d = das[np.ix_(mx, mz)]
            idd, kd = np.unravel_index(np.argmax(a_d), a_d.shape)
            dpos_das.append(np.hypot(gx[mx[ic]] - gx[mx[idd]], gz[mz[kc]] - gz[mz[kd]]))
    print(f"lateral FWHM: C++ {np.nanmean(lat_c) * 1e3:.3f} mm, NumPy {np.nanmean(lat_n) * 1e3:.3f} mm")
    print(f"largest |C++ - NumPy| within +-1 mm x +-0.5 mm of each wire: {max(diffs):.1f} dB "
          f"(median over wires {np.median(diffs):.1f} dB); with |analytic| as NumPy envelope: {max(diffs_alt):.1f} dB")
    print(f"peak position vs true: max {max(dpos) * 1e6:.0f} um; vs DAS peak: max "
          f"{(max(dpos_das) * 1e6 if dpos_das else float('nan')):.0f} um")


if __name__ == "__main__":
    main()
