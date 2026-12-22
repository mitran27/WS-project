# Standard benchmarks: TREC DL on the full collections and 13 BEIR sets

**Question.** Do the bi- vs cross-encoder results of comparisons 01, 02 and 05 hold on the standard, full-size benchmarks, where published numbers exist to check against?

| | |
|---|---|
| Compared | Every published model (9 BERT-size, plus Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B) and our own four models. |
| Held fixed | The candidates: the official TREC DL top-1000 (passages, full 8.8M collection) and top-100 (documents, full 3.2M collection); BM25 top-100 for BEIR. Each model's own input format and 512-token limit (384 for ours-qwen3-ce, 256 for ours-qwen3-bi). |
| Data | TREC DL 2019/2020 passage (43/54 judged queries), TREC DL 2019/2020 document (43/45), and FiQA, ArguAna, SCIDOCS, Quora, NQ, HotpotQA, FEVER, Climate-FEVER (at most 500 seeded test queries each). Downloaded at pinned versions by `baseline fetch` (see `data/external/MANIFEST.json`). |
| Metrics | nDCG@10; documents by FirstP and MaxP; the reproduction of the model-card TREC DL 2019 figures; per-collection paired bootstrap of the best cross- vs best bi-encoder; Kendall τ between in-domain and out-of-domain model rankings. |

## Run

```bash
python main.py baseline fetch msmarco-full msmarco-doc beir-extra   # once, about 13 GB of downloads (8.4 GB streamed and deleted)
sh baseline/baseline/comparisons/08-standard-benchmarks/run.sh
```

It needs a CUDA GPU and runs only what is still missing.

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`.
