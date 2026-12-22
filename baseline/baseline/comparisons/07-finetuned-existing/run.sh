#!/bin/sh
# Existing systems fine-tuned on our training data
# Runs what is still missing for this comparison on any machine with a CUDA GPU, then rebuilds
# RESULTS.md. BM25 pools and scoring run on CPU. The Mac GPU (MPS) is never used.
# Usage, from anywhere:  sh baseline/baseline/comparisons/07-finetuned-existing/run.sh
set -e
cd "$(dirname "$0")/../../../.."
PY=".venv/bin/python -I main.py"
$PY baseline train ft-gte-reranker-modernbert ft-bge-reranker-base ft-minilm-l12-ce ft-bge-base ft-e5-base      # skips models already trained
$PY baseline comparison 07-finetuned-existing
