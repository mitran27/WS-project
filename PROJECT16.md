# CS 6913 Project 16: course description

## The course text

This is the part of the course's Project 16 description kept in the repo. The "…" marks are gaps in the quote as stored, not words removed here. Replace this with the full text from the course page when it is available.

> *"compare the retrieval quality of different transformer-based cross-encoders and bi-encoders on standard datasets… identify a handful of encoders in the literature, download the software for them, and execute them on your data… evaluate to what degree encoders trained on one dataset, say MS MARCO, perform on another dataset, say BEIR… and see which methods are more robust."*

The course text also names passage or document datasets, training your own encoder ("say based on a recent LLM architecture"), and ClueWeb09a as another transfer target.

## How the project answers it

| Course text | Required? | Where it is answered |
|---|---|---|
| A handful of bi-encoders and cross-encoders from the literature, downloaded and run | required | 4 bi-encoders + 5 cross-encoders: `baseline/comparisons/01-pretrained-bi-vs-cross/` |
| "Passage or document datasets" | required (either kind) | Passages: MS MARCO dev, TREC DL 2019/2020 (`01`). Documents: BRIGHT long documents, FirstP vs MaxP (`04-document-ranking`) |
| "Training your own encoder, say based on a recent LLM architecture" | optional | ModernBERT-base bi- and cross-encoder on identical data, plus a Qwen3-0.6B LLM reranker (`05-trained-bi-vs-cross`). LayaRanker (`LAYARANKER_PLAN.md`) is the full version of this part |
| Trained on MS MARCO, tested elsewhere (BEIR, ClueWeb09a) | optional | BEIR, BRIGHT, FreshStack, NevIR (`02-transfer-robustness`). ClueWeb09 requires a paid licence |
| Which methods are more robust | optional | Gain over BM25, in-domain vs out-of-domain (`02`) |
| Cost of each approach | our addition | Latency and GPU memory (`06-efficiency`); dense first stage (`03-first-stage-retrieval`) |
| Training data vs architecture | our addition | Five published models fine-tuned on exactly our training data, as released vs fine-tuned (`07-finetuned-existing`) |

## Two deliverables

1. **`baseline/`:** the description above done in full, as a complete submission on its own. Its best score on every collection (`baseline/RESULTS.md` §10) is the bar LayaRanker must beat.
2. **LayaRanker:** our own reranker, the "train your own encoder" part taken further. A Laya pair encoder plus an additional self-attention module over the candidate vectors, with calibrated graded relevance and a decision layer. Plan and state: `LAYARANKER_PLAN.md`; full record: `findings.md`.

## What our proposal commits to

- The core model is a pair encoder plus **an additional self-attention module** over the candidates.
- Calibration is reported with the **Brier score and reliability plots**.
- Metrics: MAP, MRR@10, nDCG@10/100, Recall@100, latency and GPU memory.
- **The labels-only model is the main result.** Distillation and the other additions are extensions.

## Dates

| Milestone | Date |
|---|---|
| Experiments freeze | 13 Dec 2026 |
| Report and slides | 14–17 Dec |
| Our final deadline | 18 Dec |
| Course deadline | 20 Dec |
