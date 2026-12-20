#!/usr/bin/env python3
"""Figure of two k-Wave photoacoustic absorbers 0.6 mm apart, beamformed by each method.

The pair file is made by mirroring a single-absorber k-Wave file (as usbf pa-twopoint does):

    python3 scripts/plot_pa_pair.py --make-pair data/kwave_pa/pa_x0300um.h5 --pair data/pa_pair_0p6.h5
    ./build/usbf run --in data/pa_pair_0p6.h5 --out results/pa_pair_0p6 \
        --methods das,das_cf,das_scf,pdas,fdmas,slsc,mv,mv_iq,eigmv,ubp,bp \
        --dx 15e-6 --dz 15e-6 --zmin 26e-3 --zmax 29e-3
    python3 scripts/plot_pa_pair.py --run results/pa_pair_0p6 --out docs/results/kwave_pa_pair_0p6.png
"""
import argparse
import json
import shutil
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {"das": "DAS", "das_cf": "DAS+CF", "das_scf": "DAS+SCF", "pdas": "pDAS (p=2)", "fdmas": "F-DMAS",
          "slsc": "SLSC", "mv": "MV", "mv_iq": "MV (I/Q)", "eigmv": "EIGMV", "ubp": "UBP",
          "bp": "BP (no filter)"}
PROFILE = [("das", "-", "#4D4D4D"), ("fdmas", "--", "#1F77B4"), ("ubp", "-.", "#D55E00"), ("mv_iq", ":", "#000000")]


def make_pair(single: Path, pair: Path) -> None:
    shutil.copy(single, pair)
    with h5py.File(pair, "r+") as f:
        rf = f["rf"][()]
        f["rf"][...] = rf + (rf[::-1] if rf.ndim == 2 else rf[:, ::-1])  # elements reversed: mirror image
        x = float(np.ravel(f["phantom/point_x"][()])[0])
        z = float(np.ravel(f["phantom/point_z"][()])[0])
        del f["phantom/point_x"], f["phantom/point_z"]
        f["phantom/point_x"] = np.array([-x, x])
        f["phantom/point_z"] = np.array([z, z])


def plot(run: Path, out: Path, half_x=1.2e-3, half_z=0.8e-3, dr=40.0) -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                         "axes.titlelocation": "left", "savefig.bbox": "tight", "savefig.dpi": 300})
    with h5py.File(run / "images.h5", "r") as f:
        x, z = f["x"][()], f["z"][()]
        imgs = {k: f[k]["env"][()] for k in f.keys() if isinstance(f[k], h5py.Group)}
    metrics = json.loads((run / "metrics.json").read_text())["methods"]
    order = [m for m in metrics if m in imgs]
    z0 = 27.5e-3
    ix = np.nonzero(np.abs(x) <= half_x)[0]
    iz = np.nonzero(np.abs(z - z0) <= half_z)[0]
    ext = [x[ix[0]] * 1e3, x[ix[-1]] * 1e3, z[iz[-1]] * 1e3, z[iz[0]] * 1e3]

    fig, axes = plt.subplots(3, 4, figsize=(7.2, 4.6), sharex=True)
    for k, (ax, m) in enumerate(zip(axes.flat, order)):
        env = imgs[m][np.ix_(ix, iz)].T
        env = env / env.max()
        ax.imshow(20 * np.log10(np.maximum(env, 1e-12)), cmap="gray", vmin=-dr, vmax=0, extent=ext,
                  aspect="equal")
        ax.set_title(LABELS.get(m, m), pad=3)
        if k % 4 == 0:
            ax.set_ylabel("depth [mm]")
        else:
            ax.tick_params(labelleft=False)
    # Last panel: lateral profiles (maximum over +-0.15 mm in depth), linear amplitude.
    ax = axes.flat[len(order)]
    iz_p = np.nonzero(np.abs(z - z0) <= 0.15e-3)[0]
    for m, ls, c in PROFILE:
        p = imgs[m][np.ix_(ix, iz_p)].max(axis=1)
        ax.plot(x[ix] * 1e3, p / p.max(), ls=ls, color=c, lw=1.2, label=LABELS[m])
    for xs in (-0.3, 0.3):
        ax.axvline(xs, color="#B0B0B0", lw=0.6, zorder=0)
    ax.set_ylim(0, 1.08)
    ax.set_title("Lateral profile", pad=3)
    ax.set_ylabel("amplitude")
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    handles, labels = ax.get_legend_handles_labels()
    for ax in axes.flat[len(order) + 1:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("lateral [mm]")
    fig.tight_layout(h_pad=0.6, w_pad=0.4, rect=(0, 0.09, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, handlelength=2.2, bbox_to_anchor=(0.5, 0.0),
               title="Lateral profile (maximum over ±0.15 mm in depth; grey lines: true positions)",
               title_fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-pair", type=Path, help="single-absorber k-Wave file to mirror")
    ap.add_argument("--pair", type=Path, help="pair file to write (with --make-pair)")
    ap.add_argument("--run", type=Path, help="usbf run output folder (images.h5, metrics.json)")
    ap.add_argument("--out", type=Path, default=Path("docs/results/kwave_pa_pair_0p6.png"))
    a = ap.parse_args()
    if a.make_pair:
        make_pair(a.make_pair, a.pair)
    if a.run:
        plot(a.run, a.out)


if __name__ == "__main__":
    main()
