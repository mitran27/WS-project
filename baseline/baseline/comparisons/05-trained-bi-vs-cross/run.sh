#!/bin/sh
# Our own encoders: controlled bi vs cross, and an LLM reranker
# Runs what is still missing for this comparison on any machine with a CUDA GPU, then rebuilds
# RESULTS.md. BM25 pools and scoring run on CPU. The Mac GPU (MPS) is never used.
# Usage, from anywhere:  sh baseline/baseline/comparisons/05-trained-bi-vs-cross/run.sh
set -e
cd "$(dirname "$0")/../../../.."
PY=".venv/bin/python -I main.py"
$PY baseline train ours-modernbert-ce ours-modernbert-bi ours-qwen3-ce      # skips models already trained
$PY baseline comparison 05-trained-bi-vs-cross
