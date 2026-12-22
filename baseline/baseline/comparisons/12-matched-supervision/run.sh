#!/bin/sh
# Bi vs cross with matched supervision
# Runs what is still missing for this comparison on any machine with a CUDA GPU, then rebuilds
# RESULTS.md. BM25 pools and scoring run on CPU. The Mac GPU (MPS) is never used.
# Usage, from anywhere:  sh baseline/baseline/comparisons/12-matched-supervision/run.sh
set -e
cd "$(dirname "$0")/../../../.."
PY=".venv/bin/python -I main.py"
$PY baseline comparison 12-matched-supervision
