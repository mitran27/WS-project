# Robustness to query typos

**Question.** Are cross-encoders or bi-encoders hurt more when the query has a typo?

| | |
|---|---|
| Compared | Every published model, our own models, and the five published models we fine-tuned. |
| Held fixed | The candidates: the clean query's BM25 top-100 on the course subset, so the change is the reranker's own. |
| Data | TREC DL 2019/2020 (43/54 queries), each query with one typo (swap two neighbouring letters, drop one, repeat one, or hit a neighbouring key) in one word of four or more letters, chosen deterministically from the query id (`baseline/datasets.py`, `typo`), following Zhuang & Zuccon (2021). |
| Metrics | nDCG@10 clean vs with typo, the change with a paired bootstrap interval, and the mean relative change of bi- vs cross-encoders. |

## Run

```bash
sh baseline/baseline/comparisons/09-query-typos/run.sh
```

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`.
