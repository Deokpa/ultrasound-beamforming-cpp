#!/usr/bin/env python3
"""Time-reversal (TR) reconstruction of the k-Wave PA absorber files with k-wave-python.

The same reconstruction as matlab/kwave_pa_tr.m, with k-wave-python's NumPy solver, so that it
runs without MATLAB or a GPU (about 6 minutes per image on one CPU core). The port is checked
first by `--check-forward`: the forward simulation of the x = 0 absorber, made here, matches the
MATLAB file's channel data (kwave_pa_twopoint.m) to about -76 dB.

    pip install k-wave-python h5py scipy
    python3 scripts/kwave_pa_tr.py --check-forward --in data/kwave_pa
    python3 scripts/kwave_pa_tr.py --in data/kwave_pa --out data/kwave_pa_tr --workers 4

Output files have the layout described in matlab/kwave_pa_tr.m and are read by
scripts/validate/tr_eval.py.
"""
import argparse
import glob
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

F0, C, N_ELEM, PITCH, WIDTH = 5.208e6, 1540.0, 128, 0.298e-3, 0.25e-3
Z0, DX, CFL, PML = 27.5e-3, 50e-6, 0.3, 20
DEPTH, LATERAL, OFFSET = 32e-3, 44e-3, 0.5e-3
Z_LO, Z_HI, X_HALF, N_NOISE = 24e-3, 31e-3, 6e-3, 3


def setup():
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.utils.kwave_array import kWaveArray

    nx, ny = round(DEPTH / DX), round(LATERAL / DX)
    nx, ny = nx + nx % 2, ny + ny % 2
    kgrid = kWaveGrid([nx, ny], [DX, DX])
    medium = kWaveMedium(sound_speed=C, density=1000)
    kgrid.makeTime(C, CFL, 1.15 * np.hypot(Z0 + 2e-3, LATERAL / 2) / C)
    x_arr = float(kgrid.x_vec[0]) + OFFSET
    elem_x = (np.arange(1, N_ELEM + 1) - (N_ELEM + 1) / 2) * PITCH
    karray = kWaveArray(bli_tolerance=0.05, upsampling_rate=10)
    for e in elem_x:
        karray.add_line_element([x_arr, e - WIDTH / 2], [x_arr, e + WIDTH / 2])
    return kgrid, medium, karray, x_arr


def run(kgrid, medium, source, sensor):
    from kwave.kspaceFirstOrder import kspaceFirstOrder
    return kspaceFirstOrder(kgrid, medium, source, sensor, pml_size=PML, pml_inside=False,
                            backend="python", dtype=np.float32, quiet=True)


def time_reverse(sig):
    """sig: [n_elem, Nt] on the forward time axis (t = 0 at the laser shot)."""
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource

    kgrid, medium, karray, x_arr = setup()
    src = kSource()
    src.p_mask = karray.get_array_binary_mask(kgrid)
    src.p = np.asarray(karray.get_distributed_source_signal(kgrid, sig[:, ::-1]))
    sen = kSensor(mask=np.ones((int(kgrid.Nx), int(kgrid.Ny)), dtype=bool))
    sen.record = ["p_final"]
    p = np.asarray(run(kgrid, medium, src, sen)["p_final"])
    if p.shape != (int(kgrid.Nx), int(kgrid.Ny)):
        p = p.reshape(int(kgrid.Nx), int(kgrid.Ny), order="F")
    z = np.asarray(kgrid.x_vec).ravel() - x_arr
    x = np.asarray(kgrid.y_vec).ravel()
    rows = (z >= Z_LO) & (z <= Z_HI)
    cols = np.abs(x) <= X_HALF + 1e-12
    return p[np.ix_(rows, cols)].astype(np.float32), x[cols], z[rows]


def channel_signal(path, nt, fs):
    """Channel data on the forward time axis: t0 = -lag (receive impulse centre) removed with a
    cubic spline, since lag is a half-integer number of samples."""
    with h5py.File(path, "r") as f:
        rf = f["rf"][()].astype(np.float64)                       # [n_elem][n_samp]
        t0 = float(np.ravel(f["t0"])[0])
        assert abs(float(np.ravel(f["fs"])[0]) - fs) < 1e-6 * fs
    t_rf = t0 + np.arange(rf.shape[1]) / fs
    t = np.arange(nt) / fs
    sig = CubicSpline(t_rf, rf, axis=1, extrapolate=False)(t)
    return np.nan_to_num(sig), float(np.mean(rf ** 2))


def job(args):
    kind, path, out, seed = args
    kgrid, _, _, _ = setup()
    nt, fs = int(kgrid.Nt), 1.0 / float(kgrid.dt)
    t = time.time()
    if kind == "file":
        sig, power = channel_signal(path, nt, fs)
    else:
        sig, power = np.random.default_rng(1000 + seed).standard_normal((N_ELEM, nt)), None
    img, x, z = time_reverse(sig)
    np.savez(out, image=img, x=x, z=z, power=-1.0 if power is None else power)
    return f"{os.path.basename(out)}: {time.time() - t:.0f} s"


def write_h5(outdir, inputs):
    for path in inputs:
        tmp = np.load(os.path.join(outdir, os.path.basename(path).replace("pa_", "tr_").replace(".h5", ".npz")))
        with h5py.File(path, "r") as fi, h5py.File(os.path.join(outdir, os.path.basename(path).replace("pa_", "tr_")), "w") as fo:
            fo["image"] = tmp["image"]
            fo["x"], fo["z"] = tmp["x"], tmp["z"]
            fo["rf_power"] = float(tmp["power"])
            fo["phantom/point_x"] = fi["phantom/point_x"][()]
            fo["phantom/point_z"] = fi["phantom/point_z"][()]
            fo.attrs["simulator"] = "k-wave-python (NumPy backend), scripts/kwave_pa_tr.py"
    with h5py.File(os.path.join(outdir, "tr_noise.h5"), "w") as fo:
        for s in range(N_NOISE):
            tmp = np.load(os.path.join(outdir, f"noise_{s + 1}.npz"))
            fo[f"image_{s + 1}"] = tmp["image"]
        fo["x"], fo["z"], fo["n_noise"] = tmp["x"], tmp["z"], N_NOISE


def check_forward(indir):
    from kwave.data import Vector
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.utils.mapgen import make_disc

    kgrid, medium, karray, x_arr = setup()
    nx, ny = int(kgrid.Nx), int(kgrid.Ny)
    ix0 = int(round((x_arr + Z0 - float(kgrid.x_vec[0])) / DX)) + 1          # MATLAB index
    src = kSource()
    src.p0 = make_disc(Vector([nx, ny]), Vector([ix0, ny // 2 + 1]), 1).astype(float)
    p = np.asarray(run(kgrid, medium, src, kSensor(mask=karray.get_array_binary_mask(kgrid)))["p"])
    el = np.asarray(karray.combine_sensor_data(kgrid, p))
    fs = 1.0 / float(kgrid.dt)
    t_imp = np.arange(0, 2 / F0 + 1e-15, 1 / fs)
    n = len(t_imp)
    imp = np.sin(2 * np.pi * F0 * t_imp) * 0.5 * (1 - np.cos(2 * np.pi * np.arange(1, n + 1) / (n + 1)))
    rf = np.array([np.convolve(e, imp) for e in el])
    with h5py.File(os.path.join(indir, "pa_x0000um.h5"), "r") as f:
        ref = f["rf"][()]
    err = np.abs(rf - ref).max() / np.abs(ref).max()
    print(f"forward x = 0: largest |Python - MATLAB| = {20 * np.log10(err):.1f} dB of the peak")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", default="data/kwave_pa")
    ap.add_argument("--out", default="data/kwave_pa_tr")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check-forward", action="store_true")
    a = ap.parse_args()
    if a.check_forward:
        check_forward(a.indir)
        return
    os.makedirs(a.out, exist_ok=True)
    inputs = sorted(glob.glob(os.path.join(a.indir, "pa_x*um.h5")), key=lambda p: int(re.findall(r"(\d+)um", p)[0]))
    jobs = [("file", p, os.path.join(a.out, os.path.basename(p).replace("pa_", "tr_").replace(".h5", ".npz")), 0)
            for p in inputs]
    jobs += [("noise", None, os.path.join(a.out, f"noise_{s + 1}.npz"), s + 1) for s in range(N_NOISE)]
    jobs = [j for j in jobs if not os.path.exists(j[2])]
    with ProcessPoolExecutor(a.workers) as ex:
        for msg in ex.map(job, jobs):
            print(msg, flush=True)
    write_h5(a.out, inputs)
    print(f"wrote {len(inputs)} images and tr_noise.h5 to {a.out}")


if __name__ == "__main__":
    main()
