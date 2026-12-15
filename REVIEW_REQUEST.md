# Please verify my project plan

Below are (1) the proposal I submitted, word for word, (2) what is already done, (3) my resources, (4) my plan, and (5) my questions. Tell me whether the plan delivers everything the proposal promises with these resources, what is missing or risky, and what you would change. End with a verdict: **fine as is**, **fine with changes** (list them), or **needs rework**.

---

## 1. Submitted proposal (verbatim)

**Comparing Cross-Encoders and Bi-Encoders for Ranking**
CS 6913: Web Search Engines | Fall 2026 | Project #16

**Project and objectives.** We propose Project #16, Comparing Cross-Encoders and Bi-Encoders for Ranking. We will compare selected pretrained bi-encoders and cross-encoders for passage retrieval and reranking. Alongside these baselines, we will extend a pretrained decision model (System One model) with candidate-aware attention and fine-tune it to predict calibrated relevance probabilities for each passage, considering both the query and the candidate set. We will investigate whether this approach can compete with established bi-encoders and cross-encoders in ranking quality and efficiency, while assessing the calibration of its predicted probabilities.

**Proposed approach.** We will examine the ranking effectiveness and efficiency of the selected bi-encoders and cross-encoders. Bi-encoders encode queries and passages separately for efficient retrieval, while cross-encoders jointly process query-passage pairs for relevance scoring. We will investigate how models trained on MS MARCO perform on other collections. The bi-encoder will also be evaluated as a first-stage retriever to distinguish retrieval coverage from reranking quality.

Alongside these comparisons, we will adapt a pretrained System One decision model for candidate-aware passage ranking, with an emphasis on probability calibration. BM25 will retrieve candidate passages, and the decision encoder will produce a representation for each query-passage pair. An additional self-attention module will allow these representations to exchange information across candidates. A shared decision head will then predict each passage's relevance distribution, from which we will obtain ranking scores. Each passage will have its own relevance probabilities, allowing multiple passages, or none, to be relevant. We will sort relevance probabilities or expected relevance grades to obtain the ranking. Candidate attention will omit position embeddings to avoid encoding arbitrary input order. Comparing otherwise matched models with and without this module will isolate the contribution of candidate interaction. Fine-tuning will target relevance prediction and calibration, with RLCD-style training considered as an experimental option. We will also compare this system against its pointwise version. In a secondary experiment, we will use the calibrated probabilities for relevance thresholding, adaptive result counts, and abstention when no candidate meets the relevance threshold. We will also test robustness to changes in the candidate set.

**Datasets.** Training will use the course-provided one-million-passage MS MARCO subset, relevance judgments, and retrieved hard negatives, keeping training and evaluation queries separate. Core evaluation will use MS MARCO development judgments and graded TREC Deep Learning 2019/2020 judgments, accounting for subset coverage. We will extend evaluation to a selected FreshStack technical-document domain to test transfer to realistic technical questions. If time permits, selected BRIGHT tasks will test reasoning-intensive retrieval, NevIR will test sensitivity to negation, and one BEIR collection will provide an additional domain-transfer check. External benchmarks will remain held out from fine-tuning. FreshStack (CC BY-SA 4.0), BRIGHT (CC BY 4.0), and NevIR (MIT) are publicly downloadable. MS MARCO is free for non-commercial research; BEIR access and terms depend on the selected collection.

**Evaluation.** Rerankers will use identical BM25 candidate sets. We will report MAP (mean average precision), MRR@10, and NDCG@10/100, alongside bi-encoder retrieval Recall@100, latency, and GPU memory. Calibration will use Brier score and reliability plots on judged pairs with a defined relevance criterion. External datasets will use their official metrics.

**Team and deliverables.** One member leads data preparation and model adaptation; the other leads retrieval and evaluation. Both will contribute to baselines, analysis, reproducible code, and the final report.

---

## 2. Already done

**Phase 0: baseline study (complete and released)**
- 9 published encoders (4 bi-encoders, 5 cross-encoders) rerank identical BM25 top-100 candidates on MS MARCO dev (course 1M subset) and TREC DL 2019/2020.
- Transfer of the MS MARCO-trained models to 5 BEIR sets, 12 BRIGHT tasks, 5 FreshStack domains and NevIR.
- Bi-encoders as first-stage retrievers (Recall@100), long documents (FirstP vs MaxP), latency and GPU memory.
- Our own ModernBERT bi- vs cross-encoder trained on identical data, a Qwen3-0.6B reranker, and published models fine-tuned on our data.
- **Finding:** cross-encoders win in domain (+0.031 dev MRR@10), but a broadly trained bi-encoder (bge-base) is best on BRIGHT, FreshStack and long documents. Cross-encoders keep the lead on BEIR (+0.009) and NevIR negation (+0.282). Models trained only on MS MARCO transfer worst.

**Phase 1: first LayaRanker runs (≈ 34 A100 h, complete)**
- Built: Laya (ModernBERT-large) backbone with LoRA, candidate attention without position embeddings, an ordinal relevance head and a set-level head.
- Candidate attention beats the matched pointwise control on the course data: dev MRR@10 0.624 vs 0.609, 95 % CI of the difference [+0.004, +0.025].
- No LayaRanker run beats the best baseline yet:
  - dev −0.009 (not significant);
  - DL19 −0.001;
  - DL20 −0.025 (significant).
- Calibration (Platt fitted on held-out training queries) works on MS MARCO (ECE ≈ 0.002) but fails on TREC DL (ECE 0.30 on DL19): MS MARCO marks 0.9 % of pairs relevant vs 34 % of DL19's judged pairs.

---

## 3. Resources

- **A100 40 GB:** 500 hours in total, about 34 used, about 466 left.
- **Kaggle T4 ×2:** about 56 hours a week left across two accounts.
- **Measured costs:** 8k LoRA training steps ≈ 2.6 A100 h; 16k steps ≈ 5.1 h.
- **Deadlines:** experiments freeze Dec 13; report due Dec 18 (course deadline Dec 20). Today is Nov 29.

---

## 4. Plan

### Phase 2: the final submission as proposed (Nov 30 – Dec 7, ≈ 106 A100 h, +23 h if full fine-tuning wins)

**Rules**
- Labels-only training on the course 1M subset; no teacher distillation.
- Selection on validation only: 1,000 held-out training queries, separate from the calibration split, dev and TREC DL.
- Promotion gate: a query-clustered paired bootstrap over seed-averaged runs. A change must gain ≥ 0.005 MRR@10, improve on every seed, have its CI lower bound above 0, and not worsen the Brier score.
- No position embeddings in any variant; shuffle invariance is checked on CPU first.
- Four primary hypotheses, set in advance, Holm-corrected:
  - candidate attention > pointwise, on dev and on DL;
  - LayaRanker vs the best baseline, on dev and on DL.

**Sprints**

| Sprint | Dates | Work | A100 h |
|---|---|---|---|
| 2a · Recipe | Nov 30–Dec 1 | Dense hard negatives; LoRA vs full fine-tuning; learning rate (2 seeds each); composition check; ranking score (probability vs expected grade) chosen on validation | 29 |
| 2b · Architecture | Dec 2–3 | Interaction tokens, a second attention block, a leak-safe BM25 feature, mixed candidate-group sizes (2 seeds each); composition check | 30 |
| 2c · Headline | Dec 4–5 | LayaRanker vs pointwise, matched, 16k steps, 3 seeds each | 31 |
| 2d · Evaluation + package | Dec 5–7 | See below | 6 |
| | | Buffer | 10 |

**Sprint 2d covers:**
- **External sets:** FreshStack, BRIGHT, NevIR, BEIR.
- **Cost:** latency and GPU memory.
- **Robustness:** shuffled candidates, depth 20/50/100, dense instead of BM25 pools, and pools with no relevant passage.
- **Calibration on TREC DL judged pairs:** raw, MS MARCO-fitted, and cross-fitted across years.
- **Decision layer:** expected-F1 result counts and abstention vs a global threshold.
- **Subset coverage table.**
- **Report, slides and archive.**

### Phase 3: extensions only (Dec 7 – 13, ≈ 304 A100 h)

- Teacher distillation and training on the full 8.8M passages (37 h).
- 40k-step finals with seeds and leave-one-out ablations (231 h).
- Hybrid first stage and RLCD under a calibration gate (11 h).
- Full evaluation (25 h).

**Total:** ≈ 444 of 500 A100 h, leaving 56 h of margin (33 h if full fine-tuning wins). If Phase 3 slips, the Phase 2 package is the submission.

---

## 5. Questions

1. Does Phase 2 alone fulfil every commitment in the proposal? What is missing or under-specified?
2. Are the resources, the hour split between Phases 2 and 3, and the schedule realistic?
3. What would you cut, move or add?
4. Any methodology risks (selection, leakage, statistics, calibration evaluation)?
5. Verdict: fine as is / fine with changes / needs rework.
