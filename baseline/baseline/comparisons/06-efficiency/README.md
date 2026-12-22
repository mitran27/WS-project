# Efficiency: latency and GPU memory

**Question.** What does each model cost at query time?

| | |
|---|---|
| Compared | All 9 published encoders (our trained models are timed in comparison 05). |
| Held fixed | The same NVIDIA T4 GPU, one model at a time with nothing else running; 100 BM25 candidates per query; 30 TREC DL 2019 queries after one warm-up. |
| Data | TREC DL 2019 pools. |
| Metrics | Mean and p95 ms per query, peak GPU memory. Bi-encoders also with passage vectors precomputed (query encoding + 100 dot products). |

## Run

```bash
sh baseline/baseline/comparisons/06-efficiency/run.sh
```

It needs a CUDA GPU; it runs only what is still missing, so re-running it is safe. (Launchers for hosted GPUs, such as Kaggle notebooks, are not part of this repository.)

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`. `work/baseline/latency/<model>.json`.
