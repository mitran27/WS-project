#!/bin/sh
# Training seeds of our ModernBERT pair
# Runs what is still missing for this comparison on any machine with a CUDA GPU, then rebuilds
# RESULTS.md. BM25 pools and scoring run on CPU. The Mac GPU (MPS) is never used.
# Usage, from anywhere:  sh baseline/baseline/comparisons/10-training-seeds/run.sh
set -e
cd "$(dirname "$0")/../../../.."
PY=".venv/bin/python -I main.py"
$PY baseline comparison 10-training-seeds
