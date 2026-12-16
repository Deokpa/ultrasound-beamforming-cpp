#!/usr/bin/env bash
# f-k migration with and without the receive-angle apodization against DAS at the same f-number
# (docs/fkmig.md section 5). Writes docs/results/fkmig_apod.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
for f in 0.7 1.0 1.5; do
  for ph in points cyst; do
    ./build/usbf run --in "data/fieldii_${ph}.h5" --out "$T/${ph}_$f" --methods das,fkmig,fkmig_apod --fnum "$f" > /dev/null
  done
done
python3 - "$T" <<'PY'
import csv, json, sys
t = sys.argv[1]
with open("docs/results/fkmig_apod.csv", "w", newline="") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["f_number", "method", "fwhm_lat_mm", "fwhm_ax_mm", "sbr", "cnr", "gcnr", "time_s"])
    for f in ("0.7", "1.0", "1.5"):
        p = json.load(open(f"{t}/points_{f}/metrics.json"))["methods"]
        c = json.load(open(f"{t}/cyst_{f}/metrics.json"))["methods"]
        for m in ("das", "fkmig", "fkmig_apod"):
            ps, cs = p[m]["summary"], c[m]["summary"]
            w.writerow([f, m] + [round(v, 4) for v in (ps["fwhm_lat_mm"], ps["fwhm_ax_mm"], ps["sbr"], cs["cnr"], cs["gcnr"], p[m]["time_s"])])
PY
rm -r "$T"
echo "wrote docs/results/fkmig_apod.csv"
