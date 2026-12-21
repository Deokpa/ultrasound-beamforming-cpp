#!/usr/bin/env python3
"""README figure: four representative beamformers on the Field II point and cyst phantoms.

    python3 scripts/plot_hero.py --points results/fieldii_points --cyst results/fieldii_cyst \
        --out docs/results/hero.png

Columns: DAS (baseline), F-DMAS (nonlinear), MV on the analytic signal with temporal averaging
(adaptive) and SLSC (coherence). Top: point targets at 25 mm depth (x = -5, 0, 5 mm); bottom: anechoic cyst at
30 mm. Each title carries the lateral FWHM of the points and the cyst gCNR from metrics.json.
"""
import argparse
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = [("das", "DAS"), ("fdmas", "F-DMAS"), ("mv_iq_ta", "MV (I/Q, TA)"), ("slsc", "SLSC")]


def load(run: Path):
    with h5py.File(run / "images.h5", "r") as f:
        x, z = f["x"][()] * 1e3, f["z"][()] * 1e3
        imgs = {m: f[m]["env"][()].T for m, _ in METHODS}
    return x, z, imgs, json.loads((run / "metrics.json").read_text())["methods"]


def show(ax, x, z, env, xlim, zlim, dr):
    ix = (x >= xlim[0]) & (x <= xlim[1])
    iz = (z >= zlim[0]) & (z <= zlim[1])
    e = env / env.max()
    ax.imshow(20 * np.log10(np.maximum(e[np.ix_(iz, ix)], 1e-12)), cmap="gray", vmin=-dr, vmax=0,
              extent=[x[ix][0], x[ix][-1], z[iz][-1], z[iz][0]], aspect="equal", interpolation="nearest")
    ax.tick_params(labelsize=7, length=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=Path, default=Path("results/fieldii_points"))
    ap.add_argument("--cyst", type=Path, default=Path("results/fieldii_cyst"))
    ap.add_argument("--out", type=Path, default=Path("docs/results/hero.png"))
    ap.add_argument("--dr", type=float, default=60.0)
    a = ap.parse_args()
    xp, zp, ip, mp = load(a.points)
    xc, zc, ic, mc = load(a.cyst)
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.1), sharey="row", gridspec_kw={"height_ratios": [6 / 14, 10 / 12]})
    for k, (m, label) in enumerate(METHODS):
        fw = mp[m]["summary"].get("fwhm_lat_mm")
        g = mc[m]["summary"].get("gcnr")
        show(axes[0, k], xp, zp, ip[m], (-7, 7), (22, 28), a.dr)
        axes[0, k].set_title(f"{label}\nFWHM {fw:.2f} mm" if fw else label, fontsize=8, loc="left")
        show(axes[1, k], xc, zc, ic[m], (-6, 6), (25, 35), a.dr)
        axes[1, k].set_title(f"gCNR {g:.2f}", fontsize=8, loc="left")
        axes[1, k].set_xlabel("x (mm)", fontsize=8)
    axes[0, 0].set_ylabel("z (mm)", fontsize=8)
    axes[1, 0].set_ylabel("z (mm)", fontsize=8)
    fig.suptitle(f"Field II, 11 plane waves, {a.dr:.0f} dB display: points at 25 mm (top), 6 mm anechoic cyst (bottom)",
                 fontsize=8, x=0.01, ha="left")
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    fig.savefig(a.out, dpi=200)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
