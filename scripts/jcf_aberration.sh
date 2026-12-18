#!/usr/bin/env bash
# JCF vs DAS/CF/PCF under a near-field phase screen (docs/jcf.md, "Aberration"): built-in cyst
# phantom, 11 angles over +-10 deg and 75 over +-24 deg, screen RMS 0 / 25 / 50 ns with a 3 mm
# correlation length, four screen realisations (same speckle). Writes docs/results/jcf_aberration.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
M=das,das_cf,das_pcf,das_jcf
declare -A ANG=([a11]=-10:2:10 [a75w]=-24:0.64864864864865:24)
for c in a11 a75w; do
  for rms in 0 25e-9 50e-9; do
    for s in 1 2 3 4; do
      [[ "$rms" == 0 && "$s" != 1 ]] && continue   # no screen: one run is enough
      ./build/usbf simulate --phantom cyst --angles "${ANG[$c]}" --aberration "$rms" --aberr-seed "$s" --out "$T/${c}_${rms}_${s}.h5"
      ./build/usbf run --in "$T/${c}_${rms}_${s}.h5" --out "$T/${c}_${rms}_${s}" --methods "$M" >/dev/null
    done
  done
done
python3 - "$T" <<'PY'
import csv, glob, json, os, sys, collections
t = sys.argv[1]
spans = {"a11": (11, 10), "a75w": (75, 24)}
acc = collections.defaultdict(list)
for d in sorted(glob.glob(f"{t}/*/metrics.json")):
    c, rms, _ = os.path.basename(os.path.dirname(d)).split("_")
    for m, v in json.load(open(d))["methods"].items():
        s = v["summary"]
        acc[(c, float(rms), m)].append((s["gcnr"], s["cnr"]))
# gCNR gain over DAS per screen realisation (paired: same speckle and screen)
runs = collections.defaultdict(dict)
for d in sorted(glob.glob(f"{t}/*/metrics.json")):
    c, rms, s = os.path.basename(os.path.dirname(d)).split("_")
    for m, v in json.load(open(d))["methods"].items():
        runs[(c, float(rms), m)][s] = v["summary"]["gcnr"]
with open("docs/results/jcf_aberration.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["n_angles", "span_deg", "aberration_rms_ns", "method", "gcnr_mean", "cnr_mean", "runs",
                "gain_vs_das_min", "gain_vs_das_max"])
    for (c, rms, m), v in sorted(acc.items()):
        n, span = spans[c]
        g = [runs[(c, rms, m)][s] - runs[(c, rms, "das")][s] for s in runs[(c, rms, m)]]
        w.writerow([n, span, round(rms * 1e9), m, round(sum(x[0] for x in v) / len(v), 4),
                    round(sum(x[1] for x in v) / len(v), 3), len(v), round(min(g), 4), round(max(g), 4)])
PY
rm -r "$T"
echo "wrote docs/results/jcf_aberration.csv"
