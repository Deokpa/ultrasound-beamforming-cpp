#!/usr/bin/env bash
# Two-point resolution under changed conditions (docs/validation.md section 3.1):
# depth, relative phase of the two targets, and channel noise. One CSV per condition,
# concatenated into docs/results/sparrow_conditions.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
M=${METHODS:-all}
OUT=docs/results/sparrow_conditions.csv
TMP=$(mktemp -d)
run() { ./build/usbf sparrow --methods "$M" --out "$TMP/$1.csv" "${@:2}"; }
run base     --z 27.5e-3
run z15      --z 15e-3
run z40      --z 40e-3
run ph90     --z 27.5e-3 --dphase 90
run ph180    --z 27.5e-3 --dphase 180
run snr-10   --z 27.5e-3 --snr -10
run snr-20   --z 27.5e-3 --snr -20
run snr-30   --z 27.5e-3 --snr -30
cp "$TMP/base.csv" docs/results/sparrow.csv
{ head -1 "$TMP/base.csv"; for f in base z15 z40 ph90 ph180 snr-10 snr-20 snr-30; do tail -n +2 "$TMP/$f.csv"; done; } > "$OUT"
rm -r "$TMP"
echo "wrote $OUT"
