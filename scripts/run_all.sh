#!/usr/bin/env bash
# Build, test, beamform every dataset and regenerate figures + README table.
#   scripts/run_all.sh            # synthetic data from the built-in simulator (no MATLAB needed)
#   scripts/run_all.sh fieldii    # Field II data in data/fieldii_{points,cyst}.h5
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=${1:-synth}

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

if [[ "$SRC" == "synth" ]]; then
  ./build/usbf simulate --phantom points --out data/synth_points.h5
  ./build/usbf simulate --phantom cyst --out data/synth_cyst.h5
fi
for ph in points cyst; do
  ./build/usbf run --in "data/${SRC}_${ph}.h5" --out "results/${SRC}_${ph}" --methods all
done

README_ARG=()
[[ "$SRC" == "fieldii" ]] && README_ARG=(--readme README.md)
python3 scripts/plot_results.py --points "results/${SRC}_points" --cyst "results/${SRC}_cyst" \
  --out docs/results --label "$SRC" "${README_ARG[@]}"
