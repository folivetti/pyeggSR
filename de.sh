#!/usr/bin/env bash
set -euo pipefail

for run in $(seq 1 30); do
    python posttune_de.py "results_test/melanoma/run_${run}.csv" \
        --budget 1000 \
        --seed "$run" \
        --json-out "results_test/melanoma/run_${run}_tuned.json"
done
