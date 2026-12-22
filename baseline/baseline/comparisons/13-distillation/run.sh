#!/bin/sh
# Distilling Ettin-400m into our own bi- and cross-encoders
# Runs what is still missing for this comparison on any machine with a CUDA GPU, then rebuilds
# RESULTS.md. BM25 pools and scoring run on CPU. The Mac GPU (MPS) is never used.
# Usage, from anywhere:  sh baseline/baseline/comparisons/13-distillation/run.sh
set -e
cd "$(dirname "$0")/../../../.."
PY=".venv/bin/python -I main.py"
$PY baseline comparison 13-distillation
