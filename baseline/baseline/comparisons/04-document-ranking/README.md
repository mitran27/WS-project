# Document ranking: FirstP vs MaxP

**Question.** Passage encoders read at most 512 tokens. On whole web pages, how much relevance signal is lost by reading only the start (FirstP) instead of the best of several windows (MaxP)?

| | |
|---|---|
| Compared | All 9 published encoders with FirstP; MiniLM-L12, bge-reranker-base and BGE-base also with MaxP (first four 200-word windows, best window wins). |
| Held fixed | Identical BM25 top-100 document pools; page-level judgments (`gold_ids_long`). |
| Data | BRIGHT long-document setting: 8 tasks, 861 queries; e.g. biology pages have a median of 2,758 words. |
| Metrics | nDCG@10 per task and averaged. |

## Run

```bash
sh baseline/baseline/comparisons/04-document-ranking/run.sh
```

It needs a CUDA GPU; it runs only what is still missing, so re-running it is safe. (Launchers for hosted GPUs, such as Kaggle notebooks, are not part of this repository.)

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`. Run files in `work/baseline/bright-long-<task>/runs/` (`<model>.run` and `<model>.maxp.run`).
