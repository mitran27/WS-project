# Our own encoders: controlled bi vs cross, and an LLM reranker

**Question.** With the backbone, training data and hard negatives held fixed, how much does the cross-encoder architecture add over a bi-encoder? And does a small recent LLM (Qwen3-0.6B) trained on the same data beat encoder-only rerankers?

| | |
|---|---|
| Compared | ours-modernbert-bi vs ours-modernbert-ce (ModernBERT-base, identical training data), plus ours-qwen3-ce (Qwen3-0.6B with LoRA). All three are also compared with the best published model on each collection. |
| Held fixed | The same 15,761 MS MARCO training queries from the 1M subset, the same BM25 hard negatives, and the same validation queries for checkpoint selection. Evaluation exactly as in comparisons 01–04. |
| Data | Training: the MS MARCO training split of the course subset. Evaluation: every collection in comparisons 01–04, plus NevIR. |
| Metrics | Everything from comparisons 01–04, plus a cross − bi difference per collection and a training summary. |

## Run

```bash
sh baseline/baseline/comparisons/05-trained-bi-vs-cross/run.sh
```

It needs a CUDA GPU; it runs only what is still missing, so re-running it is safe. (Launchers for hosted GPUs, such as Kaggle notebooks, are not part of this repository.)

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`. Models from `baseline train`; runs in each collection's `runs/` folder.
