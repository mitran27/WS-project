# Project 16: decisions, results and the current plan

*NYU CS 6913 Web Search Engines, Fall 2026 · Project #16 "Comparing Cross-Encoders and Bi-Encoders for Ranking" · Mitran Ramesh Kumar and Sanchusri Kavitha Babu · group project, 30 % of the course grade. Written 1 Dec 2026. Detailed measurements: `findings.md` (§21 stage 3, §23 Phase 1, §24 sprint 2a); Phase 2 plan: `PHASE2.md`; Phase 0: `PHASE0.md`.*

**Goal:** good marks. Deliver every proposal commitment, measured soundly and explained clearly; do not chase a state-of-the-art leaderboard. Exception: RLCD and every decision-model part stay in.

---

## 1. Timeline of phases

| Phase                                               | What                                                                                                                                     | Compute                                           | State                                                                            |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- | -------------------------------------------------------------------------------- |
| **0 · Baseline study**                       | The course's Project 16 as described: 9 published bi-/cross-encoders, transfer, robustness, our own encoders, fine-tuned baselines, cost | Kaggle T4 ×2 (≈ 30 h + 4 h on a second account) | ✅ Released 29 Nov: branch `release/1.0.0`, tag `biencoder-vs-cross-encoder` |
| **1 · LayaRanker basics** (A100 stages 0–4) | Smoke, basics, seeds, 58k queries, 500k queries / 8.8M passages                                                                          | ≈ 34 A100 h                                      | ✅                                                                               |
| **2a · Recipe**                              | Dense negatives, full fine-tuning, learning rate                                                                                         | ≈ 17 A100 h                                      | ✅ no arm promoted                                                               |
| **2b · Backbone + architecture**             | Ettin-400m, laya-typed-decisions, 2 attention blocks (wave 1); interaction tokens, BM25 feature, mixed group sizes (wave 2)              | ≈ 37 A100 h                                      | wave 1 running                                                                   |
| **2f–2e · New architecture**                | LayaRanker-Q: Qwen3-Reranker + our decision head, decision-model teachers, RLCD                                                          | ≈ 35–45 A100 h                                  | to build                                                                         |
| **2c–2d · Headline + evaluation + package** | 3 seeds, external sets, calibration, decisions, robustness, report                                                                       | ≈ 45 A100 h                                      | Dec 4–8                                                                         |

Deadlines: experiments freeze **Dec 13**, our final deadline **Dec 18**, course deadline Dec 20. Budget: 500 A100 h; ≈ 51 used, ≈ 230 planned in total.

---

## 2. Decisions, in order, with the reason for each

### Proposal and setup (Nov 18–25)

1. **Proposal submitted:** compare published bi- and cross-encoders; extend a pretrained System One decision model with candidate-aware attention; calibrated relevance probabilities; thresholding, adaptive counts, abstention; robustness to candidate changes; RLCD optional.
2. **Backbone: Laya English** (`convaiinnovations/laya`, revision `1c5edc1…`, ModernBERT-large, 395M backbone + 26M decision head that we replace). Reason: open, Apache 2.0, a bidirectional System One decision encoder.
3. **Name: LayaRanker.** A100 runs tagged `lr-*`, kept out of GitHub main (public mailbox repo `wsfinal-hpc` holds ids only).
4. **Head design:** projection 1024→256, candidate attention with **no position embeddings** (order-invariant), ordinal head (thresholds θ1<θ2<θ3, only θ2 trained from binary labels), `[SET]` head for P(any relevant), Platt calibration, expected-F1 decision layer with abstention.
5. **Phase 0 = the baseline study as its own deliverable**, so the project is complete even if LayaRanker underperforms.

### Phase 1 (A100 stages 0–4)

6. **Stage 1–2:** candidate attention vs pointwise vs FFN control vs ModernBERT-large backbone, 3 seeds. Candidate attention ≥ pointwise; FFN control does not explain the gain.
7. **Stage 3 (58k queries, course 1M subset):** candidate attention beats pointwise significantly (dev MRR@10 0.624 vs 0.609, 95 % CI [+0.004, +0.025]). LoRA r64 does not help. **Laya ≈ plain ModernBERT-large** (decision pretraining gives no ranking advantage).
8. **Stage 4 (500k queries, 8.8M passages):** scale helps pointwise (+0.010 val), not candidate attention at 8k steps; 16k steps is best on val but not significant. A job killed after training was recovered with an **eval-only mode** (0.4 h instead of 2.7 h retraining).
9. **External audit (26 Nov)** accepted 7 of 9 points: exact BM25 for inserted positives, additive empty pools, teacher-filtered empty pools, qid-clustered bootstrap gate, OOD probes, calibration gate for RLCD, finals capped.
10. **Calibration check:** Platt on `calib` works on MS MARCO (ECE ≈ 0.002) but **fails on TREC DL** (ECE 0.30 on DL19): MS MARCO marks 0.9 % of pairs relevant vs 34 % of DL19's judged pairs (sparse labels → base-rate shift).

### Phase 2 plan and revisions (29 Nov – 1 Dec)

11. **Phase 2 = the final submission by itself** (labels only, course data, every proposal item); Phase 3 only extends it. Reviewed in three passes by an external model (Gemini via Antigravity): v1 tuned with teacher distillation while the headline was labels-only (fixed); added a Brier gate, cross-fitted DL calibration, zero-relevant pools for abstention, subset coverage, 3 headline seeds, 4 pre-registered hypotheses with Holm correction, a parameter-matched FFN control, Saerens EM label-free base-rate adaptation, five post-hoc calibrators. Declined: near-duplicate injection (identical passages get identical scores without position embeddings, so it cannot separate the models).
12. **Expected-grade ranking dropped as a choice:** with one trained threshold, E[g] and P(g≥2) give the identical order.
13. **Sprint 2a: no recipe arm passes the gate** (dense negatives +0.002, full FT 2e-5 +0.003 with worse Brier, full FT 1e-5 −0.004). R1 = R0. Full fine-tuning costs the same as LoRA (2.65 h vs 2.6 h). **The recipe is saturated.**
14. **New selection split `seldev`** (1 Dec): `val`/`calib` are MS MARCO *training* queries that relevance-pretrained backbones may have seen. `seldev` = 1,000 MS MARCO *dev* queries outside the course's 1,000 reported queries with no text match to any training query (477 removed). Selection uses `seldev` from 2b on.
15. **Backbone screen added to 2b:** laya-typed-decisions (newer Laya, same architecture) and **Ettin-reranker-400m** (ModernBERT-style, relevance-distilled, same size). Ettin loads with 0 missing weights; after 2 training steps it already scores val MRR@10 0.625 on its test queries vs 0.0 for Laya.
16. **2026 baselines to add** (Kaggle): our Phase 0 nine are 2019–2023 models; current open leaders are stronger (mxbai-rerank v2, Qwen3-Reranker, Ettin rerankers, Qwen3-Embedding, EmbeddingGemma, bge-m3).
17. **RLCD kept and moved into Phase 2** (sprint 2e); only the 40k-step finals and leave-one-out ablations were scaled back.
18. **Pivot to the new architecture (1 Dec): ranking model → decision model.** Evidence: our stage 3 (Laya ≈ ModernBERT-large), sprint 2a (recipe saturated), the Ettin early sign, the Oct 2026 paper "System One models Are Not Better Rerankers" (relevance-trained models beat decision models by 5–29 nDCG points at 0.6–9B; decision models are better calibrated), and published recipes that build decision models on Qwen (AgentJev on Qwen3-0.6B, OpenJev-4B, Kev, Open-Jev). The original route stays as the proposal-faithful comparison row; the report states the change and its evidence.

### Operations and infrastructure decisions

19. **Preflight rule:** every GPU job is first run on CPU on worst-case inputs (memory, outputs, run files read back, exactness where results must match). Adopted after Kaggle runs were lost to an out-of-memory bug on 8.5M-character BRIGHT documents.
20. **No Mac GPU (MPS)**; local work is CPU only. **No test files**; one-off checks only.
21. **Nothing optional:** every improvement is tested and kept only if validation improves (the gate).
22. **Data rules:** MS MARCO text never published; Kaggle datasets private; the public HPC repo holds ids only; tokens never printed or committed.
23. **Accounts:** only accounts in Mitran's name (mitranramesh2te, mitranrameshkumar, mitranrameshkumar2); other people's logged-in accounts are not used. The 96 GB GPU of an unrelated Kaggle competition is not used (competition compute only).
24. **Course data rebuilt (1 Dec):** the local WS3 folder was deleted; `collection_subset.tsv` re-extracted from the official collection and checked against the course checksum (match).

---

## 3. What we brought that is new

1. **A complete, reproducible bi- vs cross-encoder study** with a computed answer to "which methods are more robust" (cross-encoders win in domain by +0.031; a broadly trained bi-encoder is best on BRIGHT, FreshStack and long documents; training data matters more for robustness than architecture).
2. **Architecture vs data isolated:** same backbone and data, cross-encoder beats bi-encoder by +0.089 MRR@10; fine-tuning published models on our data does not help in domain.
3. **Candidate attention without position embeddings** for passage reranking, with a significant matched gain over pointwise and an FFN control.
4. **A diagnosed calibration failure** (sparse-label base-rate shift) and leak-free remedies (cross-fitting, label-free prior adaptation, decision-model teachers).
5. **A contamination-free selection split** (`seldev`) for comparing pretrained backbones fairly.
6. **"Which starting point is better?"** A matched experiment: decision model → ranker vs ranker → decision model, same head, data and evaluation.
7. **LayaRanker-Q:** a strong reranker given a calibrated decision head, distilled from decision-model teachers and refined with RLCD.
8. **Engineering:** exact checkpoint resume, eval-only recovery, the long-document memory fix (pair truncation pre-cut, verified exact), one-command reproducible archives.

---

## 4. Current architecture: LayaRanker-Q

```
query + BM25 top-100
   │
RANKER BACKBONE  Qwen3-Reranker-0.6B (LoRA) [variant: 4B frozen]
   h_i = last-token hidden state · r_i = Qwen's own yes−no logit
   │
DECISION HEAD (ours)  projection → 256 · candidate attention (1–2 blocks,
   no position embeddings) + [SET] token · ordinal head P(grade ≥ k) ·
   [SET] head P(any relevant)
   │
CALIBRATION  temperature / Platt on `calib`; cross-fitted on TREC DL
   │
DECISION LAYER  rank by P(relevant) · show m* = argmax expected F1 ·
   abstain if P(any) < τ
   │
OUTPUT  ranked list · calibrated probabilities · grades · count · abstain flag
```

Comparison rows: raw Qwen3-Reranker; pointwise head; no teachers; no RLCD; LayaRanker on Laya (proposed route); LayaRanker on Ettin; all baselines.

## 5. Training methodology

**Stage 1 · Teacher scoring (offline, once).** Decision models are asked the relevance decision in their native format ("Does this passage answer the query? yes/no" per passage; "Does any of them?" per pool). Each teacher's calibration is checked on `calib`/`seldev` (never TREC DL); calibrated teachers are averaged. They supply P(relevant), P(any) and grade distributions, including relevant passages MS MARCO never labelled.

**Stage 2 · Supervised distillation.**

| Term                                                        | Purpose                                              |
| ----------------------------------------------------------- | ---------------------------------------------------- |
| Listwise cross-entropy on MS MARCO labels                   | Ranking from judgments                               |
| KL toward Qwen's original scores                            | Keep ranking quality (teachers rank worse than Qwen) |
| Soft cross-entropy + 0.1 Brier toward teacher probabilities | Calibrated decisions                                 |
| `[SET]` binary cross-entropy                              | Abstention ("nothing relevant")                      |
| Ranked probability score on grades                          | Graded relevance                                     |

**Stage 3 · RLCD.** REINFORCE with zero-mean Gaussian noise on the logits; reward = strictly proper scoring rule (log + spherical; ranked probability score for grades); group-mean baseline; KL to the stage-2 model. Kept only if Brier or decision F1 improves without hurting MRR@10 (the published RLCD reward formula is not public; ours follows Laya's description and is stated as such).

**Selection and statistics.** Selection on `seldev` only; promotion gate = qid-clustered paired bootstrap over seed-averaged runs (gain ≥ 0.005 MRR@10, every seed improves, CI low > 0, Brier not worse by > 0.0005). Four pre-registered primary tests with Holm correction: candidate attention > pointwise and our system vs the best baseline, each on dev MRR@10 and pooled DL nDCG@10. Headline: 3 seeds.

## 6. Datasets

| Data                                                                                  | Size                                                        | Use                                           |
| ------------------------------------------------------------------------------------- | ----------------------------------------------------------- | --------------------------------------------- |
| MS MARCO passage, course 1M subset (`collection_subset.tsv`, sha256 `4d82fdd7…`) | 1,000,000 passages                                          | Training and evaluation corpus                |
| MS MARCO training queries + qrels; `train58` pools                                  | 58,201 queries (46,074 with a positive in the BM25 top 100) | Training (labels + hard negatives)            |
| Full MS MARCO collection (8.8M) + `train500`                                        | 500,923 queries                                             | Phase 1 scale experiment                      |
| `val` / `calib`                                                                   | 1,000 / 1,000 held-out training queries                     | Sprint 2a selection / calibration fitting     |
| `seldev`                                                                            | 1,000 MS MARCO dev queries (not the course 1,000)           | Selection from 2b on                          |
| MS MARCO dev (course)                                                                 | 1,000 queries                                               | Reporting (MRR@10)                            |
| TREC DL 2019 / 2020                                                                   | 43 / 54 queries, graded                                     | Reporting (nDCG@10), calibration (grade ≥ 2) |
| BEIR (SciFact, NFCorpus, TREC-COVID, Touché-2020, DBPedia)                           | 5 sets                                                      | Transfer (held out)                           |
| BRIGHT                                                                                | 12 tasks + 8 long-document tasks                            | Reasoning transfer, documents                 |
| FreshStack                                                                            | 5 technical domains                                         | Transfer (official nugget metrics)            |
| NevIR                                                                                 | negation pairs                                              | Negation sensitivity                          |

## 7. Baselines

**Phase 0 (published, 2019–2023):** bi-encoders msmarco-MiniLM-L6-cos-v5, bge-small-en-v1.5, bge-base-en-v1.5, e5-base-v2; cross-encoders TinyBERT-L2, MiniLM-L6, MiniLM-L12 (MS MARCO), bge-reranker-base, gte-reranker-modernbert-base. **Ours (Phase 0):** ModernBERT-base bi- and cross-encoder on identical data, Qwen3-0.6B reranker. **Fine-tuned on our data:** ft-minilm-l12-ce, ft-gte-reranker-modernbert, ft-bge-reranker-base, ft-bge-base, ft-e5-base. Current bar: dev 0.636 (bge-reranker-base), DL19 0.746 (MiniLM-L12-CE), DL20 0.750 (bge-reranker-base).

**2026 additions (planned, Kaggle):** mxbai-rerank-large-v2 and base-v2, Qwen3-Reranker-0.6B and 4B, Ettin-reranker-150m/400m, bge-reranker-v2-m3; embedders Qwen3-Embedding-0.6B, EmbeddingGemma-300m, bge-m3. Same BM25 pools and harness.

## 8. Pretrained models used

| Role                                 | Model                                                                                             | Revision / note                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| Proposed backbone                    | `convaiinnovations/laya`                                                                        | `1c5edc1…`, ModernBERT-large 395M            |
| Backbone screen                      | `convaiinnovations/laya-typed-decisions`                                                        | `a4c1ed4…`                                   |
| Backbone screen                      | `cross-encoder/ettin-reranker-400m-v1`                                                          | `5dca362…`, Apache 2.0                       |
| Backbone control                     | `answerdotai/ModernBERT-large`                                                                  |                                                 |
| **Student backbone (new)**     | `Qwen/Qwen3-Reranker-0.6B` (LoRA), `Qwen3-Reranker-4B` (frozen)                               | Apache 2.0                                      |
| Dense negative miner                 | `BAAI/bge-base-en-v1.5`                                                                         |                                                 |
| **Teachers (decision)**        | Laya, laya-typed-decisions, Kev-8B                                                                | used only if calibrated on `calib`/`seldev` |
| **Teacher (relevance anchor)** | LayaRanker (ours)                                                                                 |                                                 |
| Not used                             | Jev (API: would send MS MARCO text to a third party), Kev-27B / Clef (too large for a 40 GB A100) |                                                 |

## 9. Open items

- Sprint 2b wave 1 results (`sprint2b1.zip`), then wave 2 on the winning backbone.
- Build and preflight LayaRanker-Q (Qwen prompt format check against Qwen's own scores, teacher scoring, distillation loss, RLCD port).x
- 2026 baselines on Kaggle (mitranrameshkumar2).
- Report and slides drafted as results land; a short "who did what" section; a note to the course staff about the change of starting model, if the course requires one.

## 10. Sprint 2c results and the revised plan (5 Dec)

### 10.1 Results (12 A100 jobs, all rc 0, ≈ 44 A100 h)

Ranking, mean over seeds (dev = course dev MRR@10, DL = nDCG@10):

| System | Seeds | val MRR@10 | dev | DL19 | DL20 |
|---|---|---|---|---|---|
| BM25 | — | — | 0.398 | 0.452 | 0.491 |
| lr-core-58k (Sprint 1) | 2 | 0.554 | 0.620 | 0.737 | 0.719 |
| lr2b-ettin400 (Sprint 2b) | 2 | 0.574 | 0.647 | 0.743 | 0.740 |
| lr2c-ettin, candidate-aware (16k steps) | 3 | **0.579** | 0.642 | 0.744 | **0.747** |
| lr2c-pw, pointwise | 3 | 0.571 | 0.642 | 0.742 | 0.739 |
| lr2c-ffn, parameter-matched FFN | 2 | 0.570 | 0.648 | 0.748 | 0.740 |
| Frozen Ettin-reranker-400m (no training) | — | — | **0.656** | 0.748 | 0.740 |
| Frozen Qwen3-Reranker-0.6B | — | — | 0.605 | 0.700 | 0.687 |
| Frozen Qwen3-Reranker-4B | — | — | 0.625 | **0.752** | 0.745 |
| Frozen Qwen3-Reranker-8B | — | — | 0.624 | 0.738 | 0.720 |

Raw `seldev` MRR@10 (the pre-registered backbone screen): Ettin-400m **0.670**, Qwen-4B 0.637, Qwen-8B 0.632, Qwen-0.6B 0.621.

### 10.2 Interpretation

- Candidate attention does not change ranking quality: candidate vs pointwise is within 0.001 on dev and within 0.008 on DL. This is expected; the candidate-aware claim is about decisions (calibration, how many to return, abstention), which the frozen-head comparison tests directly.
- LoRA fine-tuning of an already MS MARCO-trained reranker does not beat the released checkpoint (0.642 vs 0.656 dev). This supports the proposal's frozen-reranker design: the reranker supplies r_i and h_i, and only the decision head is trained.
- Ettin-400m wins the backbone screen and is the main backbone. Qwen-4B is the strongest on TREC DL and serves as the comparison backbone; 8B adds nothing over 4B.

### 10.3 Head depth (literature check, 5 Dec)

Pobrotyn et al. (context-aware LTR with self-attention, arXiv 2005.10084) used 4 blocks on large LTR sets but cut to 2 for re-ranking because of severe overfitting; SetRank (1912.05891) gives no depth ablation; attentive probes on frozen features use one light attention layer; our Sprint 2b depth screen gave +0.0006 for 2 blocks. Decision: **1 block is the main head; a 2-block arm (`attn_hurdle_b2`, 3 seeds) is a secondary ablation (A1, outside the Holm family)**, promoted only if it wins beyond noise.

### 10.4 Backing the numbers (literature check, 5 Dec)

"How many passages to return" is ranked list truncation (BiCut, Choppy, AttnCut, MtCut; Meng et al. SIGIR 2024 compare 8 methods on TREC DL with BM25 → reranker and find a tuned fixed k hard to beat). Abstention for black-box rerankers is evaluated against reference-free confidence signals (top score, top-1 − top-2 margin, score spread; Gisserot-Boukhlef et al. 2024). Conformal retrieval (TRAQ, CONFLARE, conformal ranked retrieval) gives sets with a coverage guarantee. "System One Models Are Not Better Rerankers" (2026) finds decision fine-tuning does not beat reranker fine-tuning, which matches our 2c result and motivates keeping the reranker for ranking and a separate decision head. Added:

- GPU: a score-only arm (`attn_hurdle_score`, Choppy-style: does h_i add anything beyond r_i), 5 seeds instead of 3, a 58k-query training sample (`qtrain58`, the data-size ablation), Ettin-150m and Ettin-1b backbones.
- CPU (report): best fixed k and oracle k, isotonic next to Platt, abstention heuristics on the risk–coverage plots, a conformal layer (target 90%/95% coverage; achieved coverage and mean set size on DL19/DL20), Brier decomposition (reliability vs resolution).

### 10.5 Revised plan (dates are targets; freeze 13 Dec, report 18 Dec)

| When | Work | A100 h (est.) |
|---|---|---|
| 5 Dec | CPU smoke end to end (done); jobs `qstage.sh`; caches Ettin-1b, Ettin-150m, qtrain58 (Ettin-400m, Qwen-4B) | ≈ 9 |
| 6 Dec | `qstage.sh heads all` (5 arms × 5 seeds, six backbones), `qstage.sh teach` | ≈ 11 |
| 6–7 Dec | heads on qtrain58 (Ettin-400m, Qwen-4B); q-report with the new baselines | ≈ 4 |
| 7–9 Dec | `qstage.sh ext ettin400`, `ext qwen4b` (on the winning training sample) | ≈ 4 |
| 8–10 Dec | Qwen-0.6B LoRA row (2q) after its CPU check; remaining 2026 baselines (mxbai v2, bge-reranker-v2-m3, embedders) | ≈ 26 |
| 12–13 Dec | Freeze: replay metrics from saved files, manifest | 0 |
| 14–18 Dec | Report and slides | 0 |

Total ≈ 55–65 A100 h on top of ≈ 115 used (≈ 180 of 500).
