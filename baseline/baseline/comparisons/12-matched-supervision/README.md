# Bi vs cross with matched supervision

**Question.** Comparison 05 trained our bi-encoder and cross-encoder with different recipes (in-batch negatives and 3 hard negatives at 32 queries per step for the bi-encoder; 16-passage groups at 4 queries per step for the cross-encoder). How much of the cross-encoder's lead remains when the supervision is identical?

| | |
|---|---|
| Compared | ModernBERT-base as a bi-encoder (mean pooling, cosine) and as a cross-encoder (one relevance logit). |
| Held fixed | Every step draws the same 8 training queries and, per query, the same group of 1 judged positive + 7 negatives sampled from BM25 ranks 1–100 (one random stream, consumed identically). Both minimise the same listwise softmax cross-entropy over the group; the bi-encoder scores the group by cosine / 0.05 and sees no in-batch negatives. Steps (2,000), warm-up and linear decay, gradient clipping, bf16, validation every 250 steps on the same 200 queries and best-checkpoint choice are shared. |
| Varied | Learning rate: 3e-5 (the cross-encoder's original) and 5e-5 (the bi-encoder's original), so neither architecture runs only at the other's tuned rate; seeds 13, 14, 15. |
| Data | Training: the project's MS MARCO training split (as comparison 05). Evaluation: MS MARCO dev, TREC DL 2019/2020 (course subset), the five BEIR sets of comparison 02, BRIGHT (12 tasks), FreshStack (5) and NevIR. |
| Metrics | Each collection's main metric, mean ± sd over seeds; the cross − bi gap paired by seed; a paired bootstrap of the gap on seed-averaged per-query scores. |
| Note | On an H100 (torch 2.11, transformers 5.24), ModernBERT's bf16 backward pass through the cuDNN attention kernel produced NaN gradients within 70–150 steps for both architectures, so this recipe turns that kernel off (`no_cudnn_sdp`). Updates with a non-finite gradient norm would be skipped and counted in `training.json` (`skipped_nonfinite`). |

## Run

```bash
python main.py baseline train matched-bi-lr3-s13 matched-ce-lr3-s13   # and lr5, seeds 14 and 15: 12 models
sh baseline/baseline/comparisons/12-matched-supervision/run.sh
```

The models were trained and scored on a rented H100 (`python -m baseline.remote`, which runs the same plan on
copied evaluation bundles).

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`.
