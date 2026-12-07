#!/usr/bin/env bash
# The fast loop: retrains nothing. Checks the float reference against Transformers, checks the integer
# model against the spec's formulas in plain Python integers, fits the scales on the calibration
# windows, runs float and integer passes on 256 held-out windows (16,384 positions) for the
# FlashProve-tables variant and the fitted-tables variant, and prints the summary.
# Usage: ./run_all.sh [extra measure.py args, e.g. --variants all]
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error
PY=.venv/bin/python
mkdir -p results
start=$(date +%s)
$PY float_ref.py 2>/dev/null | tee results/float_vs_hf.json
$PY test_exact.py fine_all
$PY measure.py --variants default,fine_all --out results/measure.json "$@"
$PY report.py results/measure.json
echo "run_all.sh: $(( $(date +%s) - start )) s"
