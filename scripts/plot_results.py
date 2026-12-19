#!/usr/bin/env python3
"""Make the comparison figures and the README table from `usbf run` outputs.

    python scripts/plot_results.py --points results/fieldii_points --cyst results/fieldii_cyst \
        --out docs/results --readme README.md

Each results directory holds images.h5 (envelopes, dims [nx][nz]) and metrics.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS = {
    "das": "DAS", "das_cf": "DAS+CF", "das_gcf": "DAS+GCF", "das_jcf": "DAS+JCF", "das_pcf": "DAS+PCF", "das_scf": "DAS+SCF", "das_snrd": "DAS+SNRD", "pdas": "pDAS (p=2)",
    "pdas3": "pDAS (p=3)", "dmas": "DMAS", "fdmas": "F-DMAS", "mv": "MV", "mv_iq": "MV (I/Q)", "mv_iq_ta": "MV (I/Q, TA)", "eigmv": "EIGMV", "gsc": "GSC", "slsc": "SLSC",
}
TABLE_BEGIN, TABLE_END = "<!-- results-table:begin -->", "<!-- results-table:end -->"


def load(run: Path):
    with h5py.File(run / "images.h5", "r") as f:
        x, z = f["x"][()] * 1e3, f["z"][()] * 1e3
        imgs = {k: f[k]["env"][()].T for k in f.keys() if isinstance(f[k], h5py.Group)}
    metrics = json.loads((run / "metrics.json").read_text())["methods"]
    order = [m for m in metrics if m in imgs]
    return x, z, imgs, metrics, order


def image_grid(run: Path, out: Path, title: str, dr: float) -> None:
    x, z, imgs, metrics, order = load(run)
    n = len(order)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 4.0 * rows), squeeze=False)
    ext = [x[0], x[-1], z[-1], z[0]]
    for ax, m in zip(axes.flat, order):
        env = imgs[m] / imgs[m].max()
        ax.imshow(20 * np.log10(np.maximum(env, 1e-12)), cmap="gray", vmin=-dr, vmax=0,
                  extent=ext, aspect="equal")
        ax.set_title(f"{LABELS.get(m, m)}\n{metrics[m]['time_s']:.2f} s", fontsize=9)
        ax.set_xlabel("x [mm]", fontsize=8)
        ax.set_ylabel("z [mm]", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"{title} ({dr:.0f} dB dynamic range)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def bar_chart(values: dict[str, float], ylabel: str, out: Path, lower_is_better: bool) -> None:
    names = [m for m, v in values.items() if v is not None]
    vals = [values[m] for m in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar([LABELS.get(m, m) for m in names], vals, color="#4C72B0")
    ax.set_ylabel(ylabel + (" (lower is better)" if lower_is_better else " (higher is better)"))
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fmt(v, digits=2):
    return "–" if v is None else f"{v:.{digits}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=Path, required=True)
    ap.add_argument("--cyst", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("docs/results"))
    ap.add_argument("--readme", type=Path)
    ap.add_argument("--label", default="")
    ap.add_argument("--dr", type=float, default=60.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.label}_" if args.label else ""

    image_grid(args.points, args.out / f"{tag}points.png", "Point targets", args.dr)
    image_grid(args.cyst, args.out / f"{tag}cyst.png", "Anechoic cysts in speckle", args.dr)

    _, _, _, mp, order = load(args.points)
    _, _, _, mc, _ = load(args.cyst)
    bar_chart({m: mp[m]["summary"]["fwhm_lat_mm"] for m in order}, "lateral FWHM [mm]",
              args.out / f"{tag}fwhm.png", True)
    bar_chart({m: mc[m]["summary"]["gcnr"] for m in order if m in mc}, "gCNR",
              args.out / f"{tag}gcnr.png", False)

    rows = ["| Method | Lateral FWHM [mm] | Axial FWHM [mm] | SBR | CNR | gCNR | Time [s] |",
            "|---|---|---|---|---|---|---|"]
    for m in order:
        sp, sc = mp[m]["summary"], mc.get(m, {}).get("summary", {})
        rows.append(f"| {LABELS.get(m, m)} | {fmt(sp['fwhm_lat_mm'], 3)} | {fmt(sp['fwhm_ax_mm'], 3)} | "
                    f"{fmt(sp['sbr'], 1)} | {fmt(sc.get('cnr'))} | {fmt(sc.get('gcnr'))} | "
                    f"{fmt(mp[m]['time_s'])} |")
    table = "\n".join(rows)
    (args.out / f"{tag}table.md").write_text(table + "\n", encoding="utf-8")
    print(table)

    if args.readme and args.readme.exists():
        text = args.readme.read_text(encoding="utf-8")
        if TABLE_BEGIN in text and TABLE_END in text:
            head, rest = text.split(TABLE_BEGIN, 1)
            _, tail = rest.split(TABLE_END, 1)
            args.readme.write_text(f"{head}{TABLE_BEGIN}\n{table}\n{TABLE_END}{tail}", encoding="utf-8")
            print(f"updated {args.readme}")


if __name__ == "__main__":
    main()
