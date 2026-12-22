# Published bi-encoders vs cross-encoders on MS MARCO

**Question.** On MS MARCO, how much better do published cross-encoders rank than published bi-encoders when both rerank exactly the same BM25 candidates?

| | |
|---|---|
| Compared | 4 bi-encoders (msmarco-MiniLM-L6-cos-v5, BGE-small, BGE-base, E5-base-v2) and 5 cross-encoders (TinyBERT-L2, MiniLM-L6, MiniLM-L12, bge-reranker-base, gte-reranker-modernbert-base), with BM25 as the reference. |
| Held fixed | Identical BM25 top-100 pools per query; each model's own pooling and query/passage prefixes; 512-token inputs; the same relevance thresholds (MS MARCO grade ≥ 1, TREC DL grade ≥ 2 for MAP). |
| Data | MS MARCO dev (1,000 queries) and TREC DL 2019/2020 (43/54 queries) on the 1M-passage course subset. |
| Metrics | MRR@10 and MAP (dev); nDCG@10, nDCG@100 and MAP (DL19, DL20); paired bootstrap of the best cross-encoder vs the best bi-encoder. |

## Run

```bash
sh baseline/baseline/comparisons/01-pretrained-bi-vs-cross/run.sh
```

It needs a CUDA GPU; it runs only what is still missing, so re-running it is safe. (Launchers for hosted GPUs, such as Kaggle notebooks, are not part of this repository.)

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`. Run files in `work/baseline/{msmarco-dev,trec-dl19,trec-dl20}/runs/`.
