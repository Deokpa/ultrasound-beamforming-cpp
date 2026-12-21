#!/usr/bin/env python3
"""Forward k-Wave simulation of single PA absorbers with k-wave-python, at any grid spacing.

A port of matlab/kwave_pa_twopoint.m (same medium, array, receive impulse and HDF5 layout), so
that the files can be read by `usbf pa-twopoint` and `usbf run`. It is used for the grid
convergence check in docs/validation.md: the MATLAB data use a 50 um grid (15 MHz, about 6
points per wavelength at 5.2 MHz); this script repeats chosen positions at 25 um.

    python3 scripts/kwave_pa_forward.py --dx 25e-6 --radius-px 2 --x-um 0,200,300 --out data/kwave_pa_25um

At 50 um with radius 1 px, the x = 0 file matches the MATLAB file (see kwave_pa_tr.py
--check-forward, -76 dB).
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

F0, C, N_ELEM, PITCH, WIDTH = 5.208e6, 1540.0, 128, 0.298e-3, 0.25e-3
Z0, CFL, PML = 27.5e-3, 0.3, 20
DEPTH, LATERAL, OFFSET = 32e-3, 44e-3, 0.5e-3


def simulate(args):
    dx, radius_px, x_um, out = args
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder import kspaceFirstOrder
    from kwave.utils.kwave_array import kWaveArray
    from kwave.utils.mapgen import make_disc

    t_start = time.time()
    nx, ny = round(DEPTH / dx), round(LATERAL / dx)
    nx, ny = nx + nx % 2, ny + ny % 2
    kgrid = kWaveGrid([nx, ny], [dx, dx])
    medium = kWaveMedium(sound_speed=C, density=1000)
    kgrid.makeTime(C, CFL, 1.15 * np.hypot(Z0 + 2e-3, LATERAL / 2) / C)
    fs = 1.0 / float(kgrid.dt)
    x_vec, y_vec = np.asarray(kgrid.x_vec).ravel(), np.asarray(kgrid.y_vec).ravel()
    x_arr = x_vec[0] + OFFSET
    elem_x = (np.arange(1, N_ELEM + 1) - (N_ELEM + 1) / 2) * PITCH
    karray = kWaveArray(bli_tolerance=0.05, upsampling_rate=10)
    for e in elem_x:
        karray.add_line_element([x_arr, e - WIDTH / 2], [x_arr, e + WIDTH / 2])

    ix0 = int(round((x_arr + Z0 - x_vec[0]) / dx)) + 1             # MATLAB (1-based) indices
    iy = ny // 2 + 1 + int(round(x_um * 1e-6 / dx))
    src = kSource()
    src.p0 = make_disc(Vector([nx, ny]), Vector([ix0, iy]), radius_px).astype(float)
    sensor = kSensor(mask=karray.get_array_binary_mask(kgrid))
    p = np.asarray(kspaceFirstOrder(kgrid, medium, src, sensor, pml_size=PML, pml_inside=False,
                                    backend="python", dtype=np.float32, quiet=True)["p"])
    el = np.asarray(karray.combine_sensor_data(kgrid, p))
    t_imp = np.arange(0, 2 / F0 + 1e-15, 1 / fs)
    n = len(t_imp)
    imp = np.sin(2 * np.pi * F0 * t_imp) * 0.5 * (1 - np.cos(2 * np.pi * np.arange(1, n + 1) / (n + 1)))
    rf = np.array([np.convolve(e, imp) for e in el], dtype=np.float32)
    lag = (n - 1) / 2 / fs
    with h5py.File(out, "w") as f:
        f["rf"] = rf                                                   # [n_elem][n_samp]
        f["mode"], f["fs"], f["c"], f["f0"] = 1.0, fs, C, F0
        f["pitch"], f["elem_x"], f["angles"], f["t0"] = PITCH, elem_x, np.zeros(1), -lag
        f["phantom/point_x"] = np.array([y_vec[iy - 1]])
        f["phantom/point_z"] = np.array([x_vec[ix0 - 1] - x_arr])
        f.attrs["simulator"] = "k-wave-python (NumPy backend), scripts/kwave_pa_forward.py"
        f.attrs["phantom"] = "pa_single_absorber"
        f.attrs["dx"], f.attrs["radius_px"] = dx, radius_px
    return f"{os.path.basename(out)}: {rf.shape[1]} samples at {fs / 1e6:.1f} MHz, {time.time() - t_start:.0f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=25e-6)
    ap.add_argument("--radius-px", type=int, default=2)
    ap.add_argument("--x-um", default="0,200,300")
    ap.add_argument("--out", default="data/kwave_pa_25um")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(a.dx, a.radius_px, int(x), os.path.join(a.out, f"pa_x{int(x):04d}um.h5")) for x in a.x_um.split(",")]
    with ProcessPoolExecutor(a.workers) as ex:
        for msg in ex.map(simulate, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
