#!/usr/bin/env python3
"""Convert a PICMUS simulation file (USTB UFF, HDF5) to the usbf HDF5 layout (docs/DATA_FORMAT.md).

PICMUS: H. Liebgott, A. Rodriguez-Molares, F. Cervenansky, J. A. Jensen and O. Bernard,
"Plane-Wave Imaging Challenge in Medical Ultrasound", 2016 IEEE IUS, Tours, pp. 1-4,
doi:10.1109/ULTSYM.2016.7728908. The files are not redistributed here; download them from the
USTB dataset list (https://unioslo.github.io/USTB/datasets.html):
  PICMUS_simulation_resolution_distortion.uff, PICMUS_simulation_contrast_speckle.uff

  python3 scripts/picmus_to_h5.py --in PICMUS_simulation_resolution_distortion.uff \
      --out data/picmus_points.h5 [--n-tx 75|11|1]

Time convention. USTB places t = 0 where a plane wave crosses the origin, so its transmit distance is
x sin(theta) + z cos(theta). usbf starts the clock when the first element fires, which adds
L/2 |sin(theta)| (DATA_FORMAT.md). The same samples therefore get t0 = initial_time + L/2 |sin| / c.

Phantom. The UFF files hold no target list. The point positions are the 5 mm grid on which the
USTB reference image (stored in the same file) has its peaks; the cyst centres and radius were
estimated from that image's mean-intensity profile (edge at 3.5-3.6 mm). Both are only used to
place the measurement windows.
"""
import argparse

import h5py
import numpy as np

F0 = 5.208e6  # L11-4v centre frequency in the PICMUS description (not stored in the UFF file)

POINTS = ([(0.0, z) for z in (10, 15, 20, 25, 30, 35, 40, 45)]
          + [(x, z) for z in (20, 40) for x in (-15, -10, -5, 5, 10, 15)])
CYSTS = [(x, z) for z in (18, 30, 42) for x in (-12, 0, 12)]
CYST_R = 3.5e-3


def scalar(ds):
    return float(np.array(ds).ravel()[0])


def text(ds):
    return "".join(chr(int(v)) for v in np.array(ds).ravel())


def pick(n_all, n):
    """n transmit indices spread evenly over n_all, always including the centre for odd n."""
    if n >= n_all:
        return np.arange(n_all)
    if n == 1:
        return np.array([n_all // 2])
    return np.round(np.linspace(0, n_all - 1, n)).astype(int)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-tx", type=int, default=75)
    a = ap.parse_args()

    with h5py.File(a.inp, "r") as f:
        ch = f["channel_data"]
        name = text(ch["name"])
        if scalar(ch["modulation_frequency"]) != 0:
            raise SystemExit("expected RF data (modulation_frequency 0), got IQ")
        rf = np.asarray(ch["data"], dtype=np.float32)  # [n_tx][n_elem][n_samp] in C order
        fs = scalar(ch["sampling_frequency"])
        c = scalar(ch["sound_speed"])
        t_init = scalar(ch["initial_time"])
        geom = np.asarray(ch["probe/geometry"])        # rows: x, y, z, theta, phi, width, height
        elem_x = geom[0].astype(np.float64)
        pitch = scalar(ch["probe/pitch"])
        seq = ch["sequence"]
        keys = sorted(seq.keys())
        angles = np.array([scalar(seq[k]["source/azimuth"]) for k in keys])
        for k in keys:
            if np.isfinite(scalar(seq[k]["source/distance"])):
                raise SystemExit("not a plane-wave sequence")
            if "delay" in seq[k] and scalar(seq[k]["delay"]) != 0:
                raise SystemExit("non-zero wave delay is not handled")

    if rf.shape[0] != len(angles) or rf.shape[1] != len(elem_x):
        raise SystemExit(f"unexpected data shape {rf.shape}")
    idx = pick(len(angles), a.n_tx)
    half_l = 0.5 * (elem_x[-1] - elem_x[0])
    t0 = t_init + half_l * np.abs(np.sin(angles[idx])) / c

    with h5py.File(a.out, "w") as o:
        o["rf"] = rf[idx]
        o["mode"] = np.array([0.0])
        o["fs"] = np.array([fs])
        o["c"] = np.array([c])
        o["f0"] = np.array([F0])
        o["pitch"] = np.array([pitch])
        o["elem_x"] = elem_x
        o["angles"] = angles[idx]
        o["t0"] = t0
        if "resolution" in name:
            o["phantom/point_x"] = np.array([p[0] for p in POINTS]) * 1e-3
            o["phantom/point_z"] = np.array([p[1] for p in POINTS]) * 1e-3
        elif "contrast" in name:
            o["phantom/cyst_x"] = np.array([p[0] for p in CYSTS]) * 1e-3
            o["phantom/cyst_z"] = np.array([p[1] for p in CYSTS]) * 1e-3
            o["phantom/cyst_r"] = np.full(len(CYSTS), CYST_R)
    print(f"{name}: {len(idx)} of {len(angles)} transmits "
          f"({np.degrees(angles[idx].min()):.1f} to {np.degrees(angles[idx].max()):.1f} deg), "
          f"{rf.shape[1]} elements, {rf.shape[2]} samples, fs {fs / 1e6:.3f} MHz -> {a.out}")


if __name__ == "__main__":
    main()
