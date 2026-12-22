# First stage: bi-encoders vs BM25

**Question.** As first-stage retrievers over the whole corpus, do bi-encoders find more of the relevant passages than BM25? This separates retrieval coverage from reranking quality.

| | |
|---|---|
| Compared | BM25 and the 4 published bi-encoders, each retrieving its own top 100 from the full corpus. |
| Held fixed | Exact (brute-force) nearest-neighbour search, so no approximation error; the same queries and judgments as comparisons 01 and 02. |
| Data | The 1M-passage MS MARCO subset (dev, DL19, DL20) and the five BEIR corpora (up to 4.6M documents). |
| Metrics | Recall@100, plus nDCG@10 of each dense run. |

## Run

```bash
sh baseline/baseline/comparisons/03-first-stage-retrieval/run.sh
```

It needs a CUDA GPU; it runs only what is still missing, so re-running it is safe. (Launchers for hosted GPUs, such as Kaggle notebooks, are not part of this repository.)

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`. Runs named `dense-<model>.run` in each collection's `runs/` folder. Embeddings are cached in `/tmp` on the GPU machine, not kept.
