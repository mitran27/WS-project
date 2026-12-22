# BEIR (5) per collection: distilled cross-encoders, their teacher and the published cross-encoders

nDCG@10 on BM25 top 100 (the five complete BEIR collections of Part I). One-off from `work/baseline/<collection>/eval.json` (`baseline.evaluate`), 18 Dec 2026.

| Model | SciFact | NFCorpus | TREC-COVID | Touché-2020 | DBpedia | Mean |
|---|---|---|---|---|---|---|
| Distilled ModernBERT-large cross (seed 13) | 0.758 | 0.358 | 0.806 | 0.390 | 0.415 | 0.545 |
| Distilled ModernBERT-base cross (seeds 13-15) | 0.712 | 0.346 | 0.804 | 0.359 | 0.410 | 0.526 |
| Teacher: Ettin-400m | 0.739 | 0.340 | 0.764 | 0.322 | 0.427 | 0.519 |
| qwen3-reranker-0.6b | 0.746 | 0.361 | 0.839 | 0.278 | 0.403 | 0.525 |
| gte-reranker-modernbert | 0.747 | 0.337 | 0.772 | 0.301 | 0.392 | 0.510 |
| minilm-l12-ce | 0.678 | 0.324 | 0.713 | 0.270 | 0.411 | 0.479 |
| bge-reranker-base | 0.701 | 0.307 | 0.648 | 0.282 | 0.390 | 0.466 |

Paired differences of the five-collection mean (per-query bootstrap within each collection, 10,000 resamples, seed 0):

| Contrast | Difference | 95% interval | Sets ahead |
|---|---|---|---|
| large cross − teacher | +0.027 | [+0.016, +0.038] | 4 of 5 |
| base cross (seed mean) − teacher | +0.007 | [-0.003, +0.019] | 3 of 5 |
| large cross − qwen3-reranker-0.6b | +0.020 | [+0.008, +0.032] | 3 of 5 |
| teacher − qwen3-reranker-0.6b | -0.007 | [-0.019, +0.006] | 2 of 5 |
