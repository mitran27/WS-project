# Distilling Ettin-400m into our own bi- and cross-encoders

**Question.** Our own encoders (comparison 05) stay below the published ones, which had far stronger supervision. Does a stronger teacher close that gap, and does the bi- vs cross-encoder difference survive when both architectures learn from the same soft targets?

| | |
|---|---|
| Teacher | Ettin-400m (`cross-encoder/ettin-reranker-400m-v1`, revision 5dca362), the DecisionRanker backbone and the best reranker of the Part II backbone screen (0.670 MRR@10 on *seldev*). Its scores were cached once for Part II. |
| Training data | 58,199 MS MARCO training queries (the `qtrain58` pools of Part II; two queries whose text matches an evaluation or validation query dropped), 32 candidates each from the BM25 top 100, 1.86M teacher scores (`python -m baseline.distill_data work/baseline/distill`). 3.7 times the 15,761 queries of comparison 05. |
| Students | ModernBERT-base (149M) and ModernBERT-large (395M), each as a bi-encoder (mean pooling, cosine) and as a cross-encoder. Base: seeds 13, 14, 15; large: seed 13. |
| Held fixed | Every step draws 16 queries and 16 of their 32 candidates (one random stream, consumed identically); both architectures minimise the KL divergence from the teacher's softmax (temperature 1) to their own over that group, the bi-encoder scoring by cosine / 0.05. One pass (3,637 steps), warm-up and linear decay, clipping, bf16 with cuDNN attention off (see comparison 12), validation every 500 steps on the same 200 queries as every trained model, best checkpoint kept. |
| Varied | Learning rate per architecture as in comparison 05 (base: cross 3e-5, bi 5e-5; large: cross 2e-5, bi 3e-5). |
| Data | MS MARCO dev, TREC DL 2019/2020 (course subset), the five BEIR sets of comparison 02, BRIGHT (12 tasks), FreshStack (5) and NevIR, reranking the same BM25 pools as every other model. |
| Metrics | Each collection's main metric; mean ± sd over seeds for base; paired bootstraps on seed-averaged per-query scores. |

## Run

```bash
python train.py distill                                    # builds the bundle, trains the 8 students (GPU)
sh baseline/baseline/comparisons/13-distillation/run.sh         # scores what is missing (incl. the teacher), evaluates
```

The students were trained and scored on 8 rented A100s (`python -m baseline.remote` on copied evaluation bundles).

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`.
