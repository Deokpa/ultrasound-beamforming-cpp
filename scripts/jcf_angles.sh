#!/usr/bin/env bash
# JCF vs DAS/CF/PCF on the built-in cyst phantom with more transmit angles (docs/jcf.md):
# 11 and 45 angles over +-10 deg, 11 and 75 angles over +-24 deg (the paper's phantom set-up),
# clean and with channel noise at 0 and -10 dB (2 noise seeds). Writes docs/results/jcf_angles.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
M=das,das_cf,das_pcf,das_jcf
declare -A ANG=([a11]=-10:2:10 [a45]=-10:0.45454545454545:10 [a11w]=-24:4.8:24 [a75w]=-24:0.64864864864865:24)
for c in a11 a45 a11w a75w; do
  ./build/usbf simulate --phantom cyst --angles "${ANG[$c]}" --out "$T/$c.h5"
  ./build/usbf noise --in "$T/$c.h5" --out "$T/$c.csv" --snr inf,0,-10 --seeds 2 --methods "$M"
done
python3 - "$T" <<'PY'
import csv, sys, collections
t = sys.argv[1]
spans = {"a11": (11, 10), "a45": (45, 10), "a11w": (11, 24), "a75w": (75, 24)}
with open("docs/results/jcf_angles.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["n_angles", "span_deg", "method", "snr_db", "gcnr_mean", "cnr_mean", "contrast_db_mean"])
    for c, (n, span) in spans.items():
        acc = collections.defaultdict(list)
        for r in csv.DictReader(open(f"{t}/{c}.csv")):
            acc[(r["method"], r["snr_db"])].append((float(r["gcnr"]), float(r["cnr"]), float(r["contrast_db"])))
        for (m, snr), v in acc.items():
            k = len(v)
            w.writerow([n, span, m, snr] + [round(sum(x[i] for x in v) / k, 4) for i in range(3)])
PY
rm -r "$T"
echo "wrote docs/results/jcf_angles.csv"
