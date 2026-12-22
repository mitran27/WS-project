# Existing systems fine-tuned on our training data

**Question.** When a published model gets exactly the training data our models get, how much of the gap between it and our models is due to the training data rather than the architecture? And does extra MS MARCO training help it in-domain at the cost of transfer?

| | |
|---|---|
| Compared | Five published models, each **as released** and **fine-tuned by us**: cross-encoders MiniLM-L12 (`ft-minilm-l12-ce`), gte-reranker-ModernBERT (`ft-gte-reranker-modernbert`, the same family as Laya's backbone) and bge-reranker-base (`ft-bge-reranker-base`); bi-encoders BGE-base (`ft-bge-base`) and E5-base-v2 (`ft-e5-base`). Also the best of our own models from comparison 05. |
| Held fixed | Training data identical to our models': the 15,761 MS MARCO training queries of the 1M subset, the same BM25 hard negatives, 2,000 steps, and the checkpoint with the best MRR@10 on the same 200 validation queries. Each model keeps its own head, pooling, query/passage prefixes and input limit, so only the extra training changes. Learning rate 2e-5 (cross: listwise softmax over 1 positive + 15 negatives; bi: InfoNCE with 3 hard negatives plus in-batch negatives, temperature 0.02). |
| Data | Every collection in comparisons 01–04, plus NevIR. |
| Metrics | The headline metric of each collection, as released vs fine-tuned with the change, a paired bootstrap on MS MARCO dev / DL19 / DL20, and the best as released vs the best fine-tuned vs the best of ours. Latency is unchanged from comparison 06 (same architectures, same input limits). |

## Run

```bash
sh baseline/baseline/comparisons/07-finetuned-existing/run.sh
```

It needs a CUDA GPU; it runs only what is still missing, so re-running it is safe. (Launchers for hosted GPUs, such as Kaggle notebooks, are not part of this repository.)

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`. The training summary shows each model's validation MRR@10 before and after fine-tuning.
