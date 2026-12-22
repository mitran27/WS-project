# Transfer and robustness: MS MARCO-trained encoders on other collections

**Question.** Do the gains measured on MS MARCO carry over to other collections, and which methods are more robust: bi- or cross-encoders, and models trained only on MS MARCO or on broad data?

| | |
|---|---|
| Compared | The same 9 published encoders as comparison 01, grouped by architecture and by training data. |
| Held fixed | Identical BM25 top-100 pools per collection; BRIGHT's excluded ids removed; no model sees any of these collections in training. |
| Data | BEIR (SciFact, NFCorpus, TREC-COVID, Touché-2020, DBPedia), BRIGHT (12 tasks), FreshStack (5 domains), NevIR (1,383 negation pairs). |
| Metrics | Each benchmark's official metrics (nDCG@10; FreshStack α-nDCG@10, Coverage@20, Recall@50; NevIR pairwise accuracy). Transfer ratio = gain over BM25 on BEIR ÷ gain over BM25 on TREC DL, per model and per group. |

## Run

```bash
sh baseline/baseline/comparisons/02-transfer-robustness/run.sh
```

It needs a CUDA GPU; it runs only what is still missing, so re-running it is safe. (Launchers for hosted GPUs, such as Kaggle notebooks, are not part of this repository.)

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`. Run files in `work/baseline/<collection>/runs/`, NevIR results in `work/baseline/nevir/`.
