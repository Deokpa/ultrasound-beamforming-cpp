#!/usr/bin/env bash
# PICMUS simulation validation (docs/validation.md §6). Needs the two UFF files from the USTB
# dataset list in $PICMUS_DIR (default data/picmus):
#   PICMUS_simulation_resolution_distortion.uff, PICMUS_simulation_contrast_speckle.uff
# Writes docs/results/picmus.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=${PICMUS_DIR:-data/picmus}
OUT=results/picmus
mkdir -p "$OUT"
for n in 1 11 75; do
  python3 scripts/picmus_to_h5.py --in "$DIR/PICMUS_simulation_resolution_distortion.uff" --out "data/picmus_points_$n.h5" --n-tx "$n"
  python3 scripts/picmus_to_h5.py --in "$DIR/PICMUS_simulation_contrast_speckle.uff" --out "data/picmus_cyst_$n.h5" --n-tx "$n"
  # The PICMUS reference DAS: f-number 1.75, no receive apodization.
  for ph in points cyst; do
    ./build/usbf run --in "data/picmus_${ph}_$n.h5" --out "$OUT/${ph}_${n}_picmus" --methods das --fnum 1.75 --apod boxcar
  done
done
# Every method with this repository's defaults (Hann, f# 1.5), all 75 transmits.
for ph in points cyst; do
  ./build/usbf run --in "data/picmus_${ph}_75.h5" --out "$OUT/${ph}_75_all" --methods all
done
python3 - "$OUT" <<'PY'
import csv, json, sys
out = sys.argv[1]
rows = []
def add(tag, n, settings):
    p = json.load(open(f"{out}/points_{tag}/metrics.json"))["methods"]
    c = json.load(open(f"{out}/cyst_{tag}/metrics.json"))["methods"]
    for m in p:
        sp, sc = p[m]["summary"], c[m]["summary"]
        rows.append([n, settings, m, sp["fwhm_lat_mm"], sp["fwhm_ax_mm"], sp["sbr"], sc["cnr"], sc["gcnr"],
                     p[m]["time_s"]])
for n in (1, 11, 75):
    add(f"{n}_picmus", n, "boxcar f#1.75")
add("75_all", 75, "hann f#1.5")
with open("docs/results/picmus.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["n_tx", "settings", "method", "fwhm_lat_mm", "fwhm_ax_mm", "sbr", "cnr", "gcnr", "time_s_points"])
    for r in rows:
        w.writerow([f"{v:.4g}" if isinstance(v, float) else v for v in r])
print("wrote docs/results/picmus.csv")
PY
