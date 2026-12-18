# CS 6913 Project 16: course description

## The course text

> **Project #16: Comparing Cross-Encoders and Bi-Encoders for Ranking.** In this project, you would compare the retrieval quality of different transformer-based cross-encoders and bi-encoders on standard datasets. These could be either passage or document datasets. You would identify say a handful of encoders in the literature, download the software for them, and then execute them on your data. You could also, if you prefer, focus on training your own encoder, say based on a recent LLM architecture. You could also evaluate to what degree encoders trained on one dataset, say MS MARCO, perform on another dataset, say BEIR or Clueweb09a, and then see which methods are more robust.

## How the project answers it

| Course text | Where it is answered |
|---|---|
| "compare the retrieval quality of different transformer-based cross-encoders and bi-encoders" | 5 published bi-encoders and 6 published cross-encoders (4M to 0.6B parameters, MS MARCO-only and broadly trained), plus ColBERTv2 as a late-interaction model (`11`), always reranking identical candidates (`01`, `02`, `08`) |
| "on standard datasets … either passage or document datasets" | Passages: TREC DL 2019/2020 on the full 8.8M MS MARCO collection, reranking the official top-1000 (`08`), and MS MARCO dev / TREC DL on the 1M course subset (`01`). Documents: TREC DL 2019/2020 document ranking on the full collection (`08`) and BRIGHT long documents (`04`), each by FirstP and MaxP |
| "identify a handful of encoders in the literature, download the software for them, and execute them" | Each model run with its own released code conventions (pooling, prefixes, prompt, pinned revision); the published TREC DL 2019 figures of three model cards reproduced (`08`) |
| "training your own encoder, say based on a recent LLM architecture" | Bi- and cross-encoders trained by us on identical data on two backbones: ModernBERT-base (2024 encoder, `05`) and Qwen3-0.6B (2025 decoder LLM, `05`), over three seeds for ModernBERT (`10`); five published models fine-tuned on the same data (`07`) |
| "encoders trained on one dataset, say MS MARCO, perform on another dataset, say BEIR" | 13 BEIR sets (`02`, `08`), BRIGHT, FreshStack and NevIR (`02`), comparing MS MARCO-only with broadly trained models |
| "or Clueweb09a" | Not run: ClueWeb09 is distributed only under a paid licence (see Limitations in the report). BEIR, BRIGHT and FreshStack cover web, scientific, technical and reasoning-heavy text instead |
| "see which methods are more robust" | Transfer ratio of in-domain to out-of-domain gains (`02`), Kendall τ between in-domain and out-of-domain model rankings, per-collection paired bootstrap (`08`), query typos (`09`), negation (NevIR, `02`), seed variance (`10`) |
| Our additions | Latency and GPU memory (`06`); dense first-stage retrieval (`03`) |

## Two deliverables

1. **Part I, `baseline/`:** the description above done in full: the bi- vs cross-encoder study, a complete answer on its own (report Part I).
2. **Part II, CARE (Candidate-Aware Relevance Estimation):** the "train your own encoder" part taken further (report Part II). A frozen cross-encoder (Ettin-400m) keeps its ranking, and a self-attention head over all candidates' pair vectors outputs a calibrated relevance probability per passage, answerability, the expected number of relevant passages and a return count (0 = abstain). Our proposal called it LayaRanker-Q; Laya ended up only as one of the decision teachers, so we renamed it. Code: `src/rerank/q/` on the experiments branch (the final model is `src/rerank/q/serve.py`); plan history: `LAYARANKER_PLAN.md`; lab notebook: `findings.md`.

## What our proposal commits to

- The core model is a pair encoder plus **an additional self-attention module** over the candidates.
- Calibration is reported with the **Brier score and reliability plots**.
- Metrics: MAP, MRR@10, nDCG@10/100, Recall@100, latency and GPU memory.
- **The labels-only model is the main result.** Distillation and the other additions are extensions.

## Dates

| Milestone | Date |
|---|---|
| Experiments freeze (Part II locked test) | 18 Dec 2026, 01:41 EST |
| Report (no demo or slides) | 18–21 Dec |
| Submission on Brightspace | Monday 21 Dec 2026, night |
