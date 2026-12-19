#!/usr/bin/env python3
"""Independent NumPy re-implementation of every combiner, written from the equations of the
original papers, run on the C++ image grid around each Field II point target and compared with
the C++ images (results/fieldii_points/images.h5).

Per method: lateral FWHM (NumPy vs C++) averaged over the 11 targets, and the largest image
difference within +-0.5 mm of each target, in dB relative to the local peak.

    python3 scripts/validate/methods_check.py
"""
import argparse
import json

import h5py
import numpy as np
from scipy.signal import hilbert

from das_check import fwhm, load


def channel_cube(d, xs, zs, fnum=1.5, quadrature=False):
    """Delayed channel samples s[x, z, t, e] per transmit t and Hann receive weights w[x, z, e];
    s.sum(axis=2) is the transmit-compounded cube. With quadrature=True, s is complex: the
    delayed analytic signal (Hilbert transform per raw channel along time, then the same delays),
    used by the phase and joint coherence factors."""
    rf, ex, c, fs = d["rf"].astype(np.float64), d["elem_x"], d["c"], d["fs"]
    if quadrature:
        # Keep the real part bit-exact (the FFT round trip leaves ~1e-16 residue, which SLSC's
        # normalised correlation turns into +-1 on pixels where every channel is zero).
        rf = rf + 1j * hilbert(rf, axis=2).imag
    L = ex[-1] - ex[0]
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    s = np.zeros(X.shape + (len(d["angles"]), len(ex)), complex if quadrature else float)
    w = np.zeros(X.shape + (len(ex),))
    half = np.maximum(Z / (2 * fnum), d["pitch"])
    for e, xe in enumerate(ex):
        u = (xe - X) / half
        w[..., e] = np.where(np.abs(u) <= 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)
    for t, th in enumerate(d["angles"]):
        t_tx = (X * np.sin(th) + Z * np.cos(th) + 0.5 * L * abs(np.sin(th))) / c
        for e, xe in enumerate(ex):
            idx = (t_tx + np.hypot(X - xe, Z) / c - d["t0"][t]) * fs
            i0 = np.floor(idx).astype(int)
            ok = (i0 >= 0) & (i0 < rf.shape[2] - 1) & (w[..., e] > 0)
            i0c = np.clip(i0, 0, rf.shape[2] - 2)
            ch = rf[t, e]
            s[..., t, e] = np.where(ok, ch[i0c] + (idx - i0) * (ch[i0c + 1] - ch[i0c]), 0.0)
    return s, w


# ---- combiners, from the papers' equations (one pixel's active channels at a time) ----

def das(v):                      # Perrot et al. 2021, eq. 10 (apodized sum)
    return v.sum()


def cf(v):                       # Mallart & Fink 1994: |sum|^2 / (N sum |.|^2)
    n = len(v)
    return v.sum() * (v.sum() ** 2 / (n * (v ** 2).sum()) if (v ** 2).sum() > 0 else 0)


def gcf(v, m0=1):                 # Li & Li 2003: aperture-spectrum energy at |k| <= M0 / total
    P = np.fft.fft(v)
    k = np.fft.fftfreq(len(v), 1.0 / len(v))
    total = np.sum(np.abs(P) ** 2)
    return v.sum() * (np.sum(np.abs(P[np.abs(k) <= m0]) ** 2) / total if total > 0 else 0.0)


def pcf(a, w, gamma=1.0):          # Camacho et al. 2009: phase spread of the delayed analytic channels
    phi = np.angle(a)
    pha = np.where(phi >= 0, phi - np.pi, phi + np.pi)
    sf = min(phi.std(), pha.std())
    return (w * a.real).sum() * max(0.0, 1 - gamma * sf / (np.pi / np.sqrt(3)))


def jcf(a, w, alpha=2.0):          # Khetan & Mertz 2025 eq. 4: a[t, e] delayed analytic, per transmit
    v = a * w[None, :]
    m, n = v.shape
    rows, cols = np.abs(v.sum(1)) ** alpha, np.abs(v.sum(0)) ** alpha
    rows_a, cols_a = (np.abs(v) ** alpha).sum(1), (np.abs(v) ** alpha).sum(0)
    r = np.divide(rows, rows_a, out=np.zeros(m), where=rows_a > 0)  # an all-zero row/column gets weight 0
    c = np.divide(cols, cols_a, out=np.zeros(n), where=cols_a > 0)
    wt = np.outer(r, c) / (m * n) ** (alpha - 1)
    return np.abs((wt * v).sum()) / (m * n)


def scf(v, p=1.0):               # Camacho et al. 2009: |1 - sqrt(1 - mean(b)^2)|^p, b = sign
    b = np.where(v >= 0, 1.0, -1.0).mean()
    return v.sum() * abs(1 - np.sqrt(max(0.0, 1 - b * b))) ** p


def snrd(v, alpha=np.pi, beta=0.5):  # Wang & Li 2014 (Prakash eqs. 17-18)
    n = len(v)
    e = (v ** 2).sum()
    if e <= 0:
        return 0.0
    c = min(1.0, v.sum() ** 2 / (n * e))
    if c >= 1:
        return v.sum()
    eta = (n - 1) / (2 * n) * (1 - np.tanh(alpha * (c / (1 - c) - beta))) + 1 / n
    return v.sum() * c / (c + eta * (1 - c))


def pdas(v, p):                  # Shen & Hsieh 2015 / Prakash eq. 7
    a = (np.sign(v) * np.abs(v) ** (1 / p)).sum()
    return np.sign(a) * abs(a) ** p


def dmas(v):                     # Matrone et al. 2015: sum_{i<j} sign(s_i s_j) sqrt|s_i s_j|
    r = np.sign(v) * np.sqrt(np.abs(v))
    tot = 0.0
    for i in range(len(r) - 1):  # explicit double sum (not the O(N) identity used in C++)
        tot += (r[i] * r[i + 1:]).sum()
    return tot


def mv(x, frac=0.5, delta=0.01, gamma=None):
    """Synnevag et al. 2007: subarray averaging + diagonal loading. With gamma, EIGMV (Asl &
    Mahloojifar 2010, eq. 10): project w onto the eigenvectors of R with lambda >= gamma lambda_max."""
    m = len(x)
    if m < 4:
        return x.mean()
    L = int(np.clip(round(frac * m), 2, m))
    K = m - L + 1
    sub = np.stack([x[k:k + L] for k in range(K)])
    R = sub.T @ sub / K
    if np.trace(R) <= 0:
        return 0.0
    R += delta * np.trace(R) / L * np.eye(L)
    a = np.ones(L)
    ri = np.linalg.solve(R, a)
    wv = ri / (a @ ri)
    if gamma is not None:
        lam, E = np.linalg.eigh(R)          # ascending eigenvalues, orthonormal eigenvectors
        Es = E[:, lam >= gamma * lam[-1]]   # signal subspace
        wv = Es @ (Es.T @ wv)
    return wv @ sub.mean(axis=0)


def gsc(x, frac=0.5, delta=0.01):
    """Griffiths & Jim 1982: w = w_q - B w_a, w_q = a / L, w_a = (B^T R B)^-1 B^T R w_q. B is an
    orthonormal basis of the null space of a^T (scipy.linalg.null_space), not the first-difference
    matrix of the C++ code: the result must not depend on the choice of B."""
    from scipy.linalg import null_space
    m = len(x)
    if m < 4:
        return x.mean()
    L = int(np.clip(round(frac * m), 2, m))
    K = m - L + 1
    sub = np.stack([x[k:k + L] for k in range(K)])
    R = sub.T @ sub / K
    if np.trace(R) <= 0:
        return 0.0
    R += delta * np.trace(R) / L * np.eye(L)
    a = np.ones(L)
    wq = a / L
    B = null_space(a[None, :])                  # L x (L-1), B^T a = 0
    wa = np.linalg.solve(B.T @ R @ B, B.T @ R @ wq)
    return (wq - B @ wa) @ sub.mean(axis=0)


def mv_iq(x, frac=0.5, delta=0.01, rows=None):
    """MV on the delayed analytic signal x (complex): R = mean_l x_l x_l^H + loading,
    w = R^-1 a / (a^H R^-1 a), output |w^H mean_l x_l| (an envelope). Capon's beamformer is
    narrowband with complex weights (Holfort, Gran & Jensen 2009, doi:10.1109/TUFFC.2009.1040).
    With rows (the same channels at the neighbouring depths, one per row, x among them), R is also
    averaged over those depths: temporal averaging (Synnevag et al. 2009, doi:10.1109/TUFFC.2009.1263)."""
    m = len(x)
    if m < 4:
        return abs(x.mean())
    L = int(np.clip(round(frac * m), 2, m))
    K = m - L + 1
    sub = np.stack([x[k:k + L] for k in range(K)])
    snaps = sub if rows is None else np.concatenate([np.stack([r[k:k + L] for k in range(K)]) for r in rows])
    R = snaps.T @ snaps.conj() / len(snaps)   # R_ij = mean over snapshots of x_i conj(x_j)
    if np.trace(R).real <= 0:
        return 0.0
    R += delta * np.trace(R).real / L * np.eye(L)
    a = np.ones(L)
    ri = np.linalg.solve(R, a)
    wv = ri / (a @ ri).real
    return abs(wv.conj() @ sub.mean(axis=0))


def slsc_image(s, w, q=0.2, h=8):  # Lediju et al. 2011, axial kernel 2h+1 rows
    nx, nz, ne = s.shape
    out = np.zeros((nx, nz))
    for ix in range(nx):
        for iz in range(nz):
            act = np.nonzero(w[ix, iz] > 0)[0]
            if len(act) < 2:
                continue
            a, b = act[0], act[-1] + 1
            n = b - a
            M = min(n - 1, max(1, int(round(q * n))))
            k0, k1 = max(0, iz - h), min(nz, iz + h + 1)
            seg = s[ix, k0:k1, a:b]
            nrm = np.sqrt((seg ** 2).sum(axis=0))
            tot = 0.0
            for m in range(1, M + 1):
                num = (seg[:, :-m] * seg[:, m:]).sum(axis=0)
                den = nrm[:-m] * nrm[m:]
                ok = den > 0
                tot += (num[ok] / den[ok]).sum() / (n - m)
            out[ix, iz] = max(tot, 0.0)
    return out


def bandpass_2f0(img, dz, f0, c):  # F-DMAS: Gaussian band-pass at 2 f0 along depth (k = 2 x 2f0/c)
    k_rf = 2 * f0 / c
    n = 1 << int(np.ceil(np.log2(img.shape[1])))
    kk = np.abs(np.fft.fftfreq(n, dz))
    sigma = k_rf / (2 * np.sqrt(2 * np.log(2)))
    h = np.exp(-0.5 * (kk - 2 * k_rf) ** 2 / sigma ** 2)
    return np.real(np.fft.ifft(np.fft.fft(img, n, axis=1) * h, axis=1))[:, :img.shape[1]]


METHODS = ["das", "das_cf", "das_gcf", "das_jcf", "das_pcf", "das_scf", "das_snrd", "pdas", "pdas3", "dmas", "fdmas", "mv", "mv_iq", "mv_iq_ta", "eigmv", "gsc", "slsc"]


def numpy_image(method, st, w, d, dz):
    if method == "das_jcf":  # per transmit, amplitude output (no Hilbert envelope)
        nx, nz = st.shape[:2]
        out = np.zeros((nx, nz))
        for ix in range(nx):
            for iz in range(nz):
                act = w[ix, iz] > 0
                out[ix, iz] = jcf(st[ix, iz][:, act], w[ix, iz, act])
        return out
    s = st.sum(axis=2)
    if method in ("mv_iq", "mv_iq_ta"):  # analytic channels, amplitude output (no Hilbert envelope)
        h = 8 if method == "mv_iq_ta" else 0  # axial window of 2h+1 image rows
        nx, nz = s.shape[:2]
        out = np.zeros((nx, nz))
        for ix in range(nx):
            for iz in range(nz):
                act = w[ix, iz] > 0
                rows = [s[ix, r, act] for r in range(max(0, iz - h), min(nz, iz + h + 1))] if h else None
                out[ix, iz] = mv_iq(s[ix, iz, act], rows=rows)
        return out
    if method != "das_pcf":
        s = s.real  # every other method uses the delayed RF only
    nx, nz, _ = s.shape
    if method == "slsc":
        return slsc_image(s, w)
    out = np.zeros((nx, nz))
    for ix in range(nx):
        for iz in range(nz):
            act = w[ix, iz] > 0
            if method == "das_pcf":
                out[ix, iz] = pcf(s[ix, iz, act], w[ix, iz, act])
                continue
            if method in ("mv", "eigmv"):
                out[ix, iz] = mv(s[ix, iz, act], gamma=0.5 if method == "eigmv" else None)
                continue
            if method == "gsc":
                out[ix, iz] = gsc(s[ix, iz, act])
                continue
            v = (w[ix, iz] * s[ix, iz])[act]
            f = {"das": das, "das_cf": cf, "das_gcf": gcf, "das_scf": scf, "das_snrd": snrd, "pdas": lambda u: pdas(u, 2.0),
                 "pdas3": lambda u: pdas(u, 3.0), "dmas": dmas, "fdmas": dmas}[method]
            out[ix, iz] = f(v)
    if method == "fdmas":
        out = bandpass_2f0(out, dz, d["f0"], d["c"])
    return np.abs(hilbert(out, axis=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fieldii_points.h5")
    ap.add_argument("--images", default="results/fieldii_points/images.h5")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    d = load(a.data)
    d["pitch"] = float(np.ravel(h5py.File(a.data, "r")["pitch"][()])[0])
    img = h5py.File(a.images, "r")
    gx, gz = img["x"][()], img["z"][()]
    dz = gz[1] - gz[0]
    res = {}
    cubes = []
    for x0, z0 in zip(d["px"], d["pz"]):
        mx = np.nonzero(np.abs(gx - x0) <= 1.5e-3)[0]
        mz = np.nonzero(np.abs(gz - z0) <= 1.2e-3)[0]
        cubes.append((mx, mz, *channel_cube(d, gx[mx], gz[mz], quadrature=True)))
    for m in a.methods.split(","):
        cpp_env = img[m + "/env"][()]
        lat_np, lat_cpp, diff = [], [], []
        for (mx, mz, s, w), z0 in zip(cubes, d["pz"]):
            e_np = numpy_image(m, s, w, d, dz)
            e_cpp = cpp_env[np.ix_(mx, mz)].astype(float)
            # Compare where both use the full axial context: central +-0.5 mm.
            cz = np.abs(gz[mz] - z0) <= 0.5e-3
            a_np = e_np[:, cz] / e_np[:, cz].max()
            a_cpp = e_cpp[:, cz] / e_cpp[:, cz].max()
            diff.append(20 * np.log10(np.abs(a_np - a_cpp).max() + 1e-12))
            kz = np.argmax(a_cpp.max(axis=0))
            lat_cpp.append(fwhm(a_cpp[:, kz], gx[1] - gx[0]))
            lat_np.append(fwhm(a_np[:, np.argmax(a_np.max(axis=0))], gx[1] - gx[0]))
        res[m] = {"lat_cpp_mm": float(np.nanmean(lat_cpp) * 1e3), "lat_numpy_mm": float(np.nanmean(lat_np) * 1e3),
                  "max_diff_db": float(np.max(diff))}
        r = res[m]
        print(f"| {m} | {r['lat_cpp_mm']:.3f} | {r['lat_numpy_mm']:.3f} | {r['max_diff_db']:.1f} dB |", flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
