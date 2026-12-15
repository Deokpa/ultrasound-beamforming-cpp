#!/usr/bin/env python3
"""Summarise `usbf noise` sweeps: mean over noise realisations, a figure and markdown tables.

    python3 scripts/plot_noise.py --points docs/results/noise_fieldii_points.csv \
        --cyst docs/results/noise_fieldii_cyst.csv --out docs/results
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"das": "DAS", "das_cf": "DAS+CF", "das_gcf": "DAS+GCF", "das_jcf": "DAS+JCF", "das_pcf": "DAS+PCF", "das_scf": "DAS+SCF", "das_snrd": "DAS+SNRD", "pdas": "p-DAS (p=2)",
          "pdas3": "p-DAS (p=3)", "dmas": "DMAS (no band-pass)", "fdmas": "F-DMAS", "mv": "MV",
          "eigmv": "EIGMV", "slsc": "SLSC"}


def load(path):
    rows = list(csv.DictReader(open(path)))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    snrs = list(dict.fromkeys(r["snr_db"] for r in rows))
    agg = defaultdict(list)
    for r in rows:
        agg[(r["method"], r["snr_db"])].append(r)

    def stat(m, s, key):
        v = [float(r[key]) for r in agg[(m, s)] if r[key] != ""]
        if not v:
            return math.nan, math.nan
        mu = sum(v) / len(v)
        sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
        return mu, sd

    return methods, snrs, stat


def snr_value(s):
    return math.inf if s == "inf" else float(s)


def breakdown(methods, snrs, stat, key, level):
    """Highest SNR where the metric first drops below `level` (linear interpolation in dB)."""
    out = {}
    finite = sorted([s for s in snrs if s != "inf"], key=snr_value, reverse=True)
    for m in methods:
        prev = None
        out[m] = None
        for s in finite:
            v = stat(m, s, key)[0]
            if v < level:
                if prev is None:
                    out[m] = f"> {s}"
                else:
                    (s0, v0) = prev
                    x = snr_value(s0) + (level - v0) * (snr_value(s) - snr_value(s0)) / (v - v0)
                    out[m] = f"{x:.1f}"
                break
            prev = (s, v)
        if out[m] is None:
            out[m] = f"< {finite[-1]}"
    return out


def table(methods, snrs, stat, key, fmt):
    head = "| Method | " + " | ".join("clean" if s == "inf" else f"{s} dB" for s in snrs) + " |"
    lines = [head, "|---" * (len(snrs) + 1) + "|"]
    for m in methods:
        cells = []
        for s in snrs:
            mu, _ = stat(m, s, key)
            cells.append("–" if math.isnan(mu) else fmt.format(mu))
        lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True)
    ap.add_argument("--cyst", required=True)
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--label", default="fieldii")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pm, ps, pstat = load(a.points)
    cm, cs, cstat = load(a.cyst)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    panels = [(axs[0], cm, cs, cstat, "gcnr", "gCNR (cysts)"),
              (axs[1], cm, cs, cstat, "contrast_db", "Cyst contrast [dB]"),
              (axs[2], pm, ps, pstat, "floor_db", "Noise floor around points [dB re peak]")]
    for ax, methods, snrs, stat, key, title in panels:
        finite = [s for s in snrs if s != "inf"]
        x = [snr_value(s) for s in finite]
        for m in methods:
            mu = [stat(m, s, key)[0] for s in finite]
            sd = [stat(m, s, key)[1] for s in finite]
            ax.errorbar(x, mu, yerr=sd, marker="o", ms=3, capsize=2, label=LABELS.get(m, m))
        ax.set_xlabel("Channel SNR [dB]")
        ax.set_title(title)
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle("Noise robustness, Field II data (AWGN on the channel data, 3 noise realisations)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"noise_{a.label}.png"), dpi=130)

    bd = breakdown(cm, cs, cstat, "gcnr", 0.5)
    md = ["### gCNR (mean of two 3 mm cysts)", "", table(cm, cs, cstat, "gcnr", "{:.2f}"), "",
          "### Cyst contrast [dB]", "", table(cm, cs, cstat, "contrast_db", "{:.1f}"), "",
          "### Noise floor around the point targets [dB re peak]", "",
          table(pm, ps, pstat, "floor_db", "{:.1f}"), "",
          "### Lateral FWHM [mm]", "", table(pm, ps, pstat, "fwhm_lat_mm", "{:.2f}"), "",
          "### Channel SNR at which gCNR falls below 0.5", "",
          "| Method | SNR [dB] |", "|---|---|"]
    md += [f"| {LABELS.get(m, m)} | {bd[m]} |" for m in cm]
    with open(os.path.join(a.out, f"noise_{a.label}_tables.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
