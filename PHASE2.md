# Phase 2: LayaRanker as the final submission

*Phase 2 must stand on its own as the submission the proposal promised: labels-only, trained on the course data, every proposal commitment measured. Phase 3 only extends it (teacher distillation, 8.8M passages, longer training, RLCD). If Phase 3 slips, the Phase 2 package is what we hand in.*

v4, 29 Nov: revised after three external review passes (Gemini via Antigravity). v1 tuned the recipe with teacher distillation while the headline is labels-only; v2 left the full-fine-tuning cost, one 1-seed arm and four details open. Awaiting the team's review. Plan of record for sprints: findings.md §22; Phase 1 results: §23.

## Where we start (end of Phase 1)

| | val MRR@10 | dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 |
|---|---|---|---|---|
| LayaRanker core, course 1M subset, 58k queries, 8k steps (R0 base, seeds 13 + 14) | 0.557 / 0.551 | 0.624 / 0.617 | 0.734 / 0.740 | 0.725 / 0.712 |
| Pointwise control, same data | 0.545 | 0.609 | 0.716 | 0.694 |
| **Best published baseline (Phase 0)** | | **0.636** | **0.746** | **0.750** |

Candidate attention beats pointwise on the course data (dev 95 % CI [+0.004, +0.025]). No LayaRanker run beats the best baseline yet (dev −0.012 n.s., DL19 within noise, DL20 −0.025 significant). Calibration works on MS MARCO but not on TREC DL (base-rate shift, findings §23).

## Fixed rules for Phase 2

- **Data:** the course 1M-passage subset, MS MARCO training judgments, BM25 (and dense) retrieved hard negatives, the 58k all-eligible training queries. No teacher labels, no 8.8M passages (both Phase 3).
- **Selection on `seldev`** from sprint 2b on (1,000 MS MARCO dev queries outside the course dev set, no text match to any training query; a backbone pretrained on MS MARCO train cannot have seen them). Sprint 2a selected on val (1,000 held-out MS MARCO training queries). Gate = qid-clustered paired bootstrap over seed-averaged val runs: gain ≥ 0.005 MRR@10, every seed improves, CI low > 0, **and val Brier (judged positives vs the rest of the pool) not worse by more than 0.0005**. Dev, DL19/20 and external sets are reported, never used to choose.
- **Candidate attention has no position embeddings** in every variant; each variant's shuffle invariance is checked on CPU before its GPU run.
- **Ranking score:** P(grade ≥ 2) from the ordinal head. Expected grade gives the identical ranking in Phase 2: only the grade-2 threshold is trained and grades 1 and 3 sit at fixed offsets from the same score, so E[g] rises with it. Expected-grade ranking becomes a real choice only with learned grade thresholds (teacher grades, Phase 3); the [SET] head is used only for counts and abstention.
- **Pointwise control** = same backbone, head, loss, data, steps and seeds with the candidate-attention module removed (per-passage parts such as [INT] tokens or a BM25 feature are kept).
- **Primary hypotheses:** four tests, Holm-corrected jointly: H1-dev and H1-DL (candidate attention > pointwise, one-sided), H2-dev and H2-DL (LayaRanker vs the best Phase 0 reranker, two-sided); dev = MRR@10, DL = nDCG@10 over DL19+20 pooled. Everything else is descriptive.
- **Composition:** winning arms of a sprint are combined and confirmed with one 2-seed run before the next sprint starts (2a→2b, 2b→2c).
- **No Mac GPU; every GPU job is preflighted on CPU** (memory, outputs, run files read back).

## Proposal commitments → Phase 2 deliverables

| # | Proposal | Phase 2 deliverable | Where |
|---|---|---|---|
| 1 | System One decision model + additional self-attention across candidates (no position embeddings) + shared decision head predicting each passage's relevance distribution; multiple or none relevant; rank by probability or expected grade | Laya + candidate attention + ordinal head + [SET] head; ranking by P(grade ≥ 2), which equals expected-grade order with this head | built; 2a–2c |
| 2 | Compete with bi-/cross-encoders in quality and efficiency | Headline LayaRanker vs all Phase 0 rerankers, identical BM25 top-100 pools, paired bootstrap (H2); latency + peak GPU memory with comparison 06's protocol | 2d |
| 3 | Matched models with/without the module; vs pointwise | Headline pair × **3 seeds** (H1) | 2d |
| 4 | Fine-tuning targets relevance prediction and calibration; Brier + reliability plots on judged pairs with a defined criterion | Loss: ordinal + BCE terms (calibration targets); Brier gate in selection. **Primary calibration on TREC DL judged pairs** (relevant = grade ≥ 2): raw, Platt fitted on `calib`, and **cross-fitted across years** (fit DL19 → report DL20 and reverse; leak-free). Post-hoc calibrators compared side by side on CPU, all fitted on `calib`: raw sigmoid, temperature (1 parameter), Platt (2), beta (3), isotonic. External sets (BEIR, BRIGHT, FreshStack judged pairs; not NevIR, which is pairwise) reported raw and MS MARCO-Platt-calibrated, to separate what training calibrates from post-hoc base-rate alignment. MS MARCO shown as "judged positive vs unjudged", with that caveat | 2b–2d |
| 5 | RLCD-style training, experimental option | **Sprint 2e:** RLCD fine-tuning from the headline checkpoints (2 seeds) under the calibration gate; kept only if Brier or decision F1 improves without hurting MRR@10, otherwise reported as a tested negative | 2e |
| 6 | Thresholding, adaptive result counts, abstention when no candidate meets the threshold | Expected-F1 counts and a fixed probability threshold vs fixed top-10, and [SET]-head abstention vs max-passage-probability abstention (thresholds tuned on `calib`): set F1, count error, risk–coverage on DL19/20 and on the ≈ 23 % of dev queries whose BM25 top-100 holds no judged positive; **abstention on zero-relevant pools** built by removing every passage judged grade ≥ 1 from DL pools and backfilling from BM25 ranks 101+ so each pool keeps 100 candidates | 2d |
| 7 | Robustness to changes in the candidate set | Shuffle invariance (3 orders), depth 20/50/100, BM25 vs dense candidate pools | 2d |
| 8 | Train on the course subset, keep train and eval queries separate | All Phase 2 training on the course subset; split provenance documented | all |
| 9 | Dev + DL19/20 accounting for subset coverage; FreshStack; if time BRIGHT, NevIR, one BEIR collection | Coverage table (judged positives present in the 1M subset per split; metrics with and without coverage normalisation); FreshStack + BRIGHT + NevIR + BEIR with Phase 0's harness, for the headline pair only | 2d |
| 10 | MAP, MRR@10, NDCG@10/100, Recall@100, latency, GPU memory; official external metrics | Same tables and generator as Phase 0 | 2d |
| — | Reproducible code and the final report | Report, slides and archive from one generator; code on the release branch; every run reproducible from `runs.tsv` | 2d |

## Sprints (labels-only, course subset)

Measured costs: 8k LoRA steps ≈ 2.6 A100 h, 16k ≈ 5.1 h (stages 3–4). Full fine-tuning is first measured with a 200-step run.

| Sprint | Dates | Runs | A100 h | Release |
|---|---|---|---|---|
| 2a · Recipe | Nov 30–Dec 1 | Base = existing core-58k s13 + s14. × 2 seeds, 8k steps: dense hard negatives (2 × 2.6, plus 0.5 for a bi-encoder pass over the 1M subset); full fine-tuning (step cost measured first, ≈ 2 × 4.5); full-FT learning-rate alternative (2 × 4.5); composition check (≈ 5); Brier gate on CPU | 29 | R1, Dec 1 |
| 2b · Architecture | Dec 2–3 | × 2 seeds on R1: [INT] tokens, 2 attention blocks, leak-safe BM25 feature, mixed group sizes 16–64 (LoRA ≈ 22 h), composition check (≈ 5). If R1 picks full fine-tuning (≈ 36 h for the 4 arms), architecture is screened with LoRA and only the composition check uses full FT | 30 | R2, Dec 3 |
| 2c · Headline | Dec 4–5 | R2 recipe, 16k steps: LayaRanker × 3 seeds + pointwise × 3 seeds (LoRA ≈ 31; full FT ≈ 54, paid from the contingency below). Parameter-matched FFN control (candidate attention replaced by an equal-parameter FFN) × 2 seeds at 8k, matched to R2's composition-check runs (5.2) | 36 | R3, Dec 5 |
| 2d · Evaluation + package | Dec 5–7 | Headline pair, 6 models: external sets FreshStack + BRIGHT + NevIR + 5 BEIR (≈ 25 min per model, ≈ 3), latency/memory (0.5), robustness: shuffle, depth, dense, hybrid (BM25 + bi-encoder, reciprocal rank fusion) and zero-relevant pools (≈ 2.5). CPU: calibration, decision layer, coverage, H1/H2 tests, the additions below, report + slides + archive | 6.5 | **R-submit, Dec 7** |
| | | Buffer (failed runs, reruns) | 10 | |
| | | **Phase 2 total (LoRA path)** | **≈ 112** | |
| | | Contingency if R1 picks full fine-tuning (2c at ≈ 54 h) | +23 | |

Waves run in parallel where the Torch limit allows (2a: one wave of 7 plus the composition check; 2b: two waves of 4 plus the composition check; 2c: one wave of 6), so wall time is about 1 day per sprint. If a sprint slips, 2b drops its weakest arm first; 2c and 2d are never cut.

## Additions after review 3 (CPU unless noted)

- **Seed ensembles:** probabilities averaged over the 3 headline seeds, for LayaRanker and pointwise alike; reported as extra rows with their 3× serving cost. H1/H2 stay on single models (seed-averaged per query).
- **Label-free base-rate adaptation:** Saerens EM prior adjustment of the MS MARCO-Platt probabilities over each target pool, needing no target labels; reported next to raw, MS MARCO-Platt and cross-fitted DL calibration. Exploratory: DL judged pairs are a pooled, biased subset of the 100 candidates.
- **Grade ≥ 1 and grade = 3 reliability on DL19/20:** a diagnostic of the fixed, untrained ordinal offsets (they are not trained with binary labels). Expected-F1 counts stay on the binary grade ≥ 2 probability.
- **Backbone control:** the existing ModernBERT-large run (`lr-core-mbl-58k-s13`, stage 3 recipe, 1 seed) through the same calibration and decision analysis, labelled as such.
- **Length-sorted batching for latency:** kept only if a CPU check shows identical scores (within float tolerance) to the evaluated code path; evaluation and latency always use the same code.
- **Report:** results grouped by retrieval regime (factoid MS MARCO/DL; multi-nugget FreshStack, α-nDCG@10 and Coverage@20; reasoning BRIGHT; negation NevIR), 3–4 query-level case studies (pool-level score shifts, [SET] abstention on the ≈ 23 % of dev queries with no positive in the BM25 top 100), and one command that rebuilds every table, Holm-adjusted p-value, reliability diagram and risk–coverage curve from the archived run files.
- **Declined:** near-duplicate injection. Candidate attention has no position embeddings, so identical passages get identical scores exactly as in pointwise; the test would not separate the two and needs GPU re-scoring.

## Progress

- **2a done (1 Dec): no arm promoted** (findings §24). R1 = R0. Full fine-tuning costs the same as LoRA, so the contingency is released.
- **2b wave 1 submitted:** backbone screen (Ettin-reranker-400m, laya-typed-decisions) and 2 attention blocks, 2 seeds each, selected on `seldev`. Wave 2 (interaction tokens, leak-safe BM25 feature, mixed group sizes) follows. Ettin-reranker-1b only if the 400m wins clearly. If a non-Laya backbone wins, the headline uses it and the report says the proposal's System One backbone was replaced, with Laya kept as the proposal-faithful row.

## Sprint 2e · RLCD (added 1 Dec)

Every decision-model part stays in the submission: Laya backbone row, candidate attention, ordinal + [SET] heads, calibration, decision layer, and **RLCD** (proposal: "RLCD-style training considered as an experimental option"). RLCD moves from Phase 3 into Phase 2 (Dec 6–7, ≈ 8–10 A100 h, 2 seeds from the headline checkpoints). RLCD exists in the feature-cache trainer and is ported to end-to-end fine-tuning first (CPU preflight). Phase 3 scales back to Ettin-1b (if the 400m wins), one distillation run and the 2026 baselines; the 40k-step finals and leave-one-out ablations are dropped for grading value per cost.

## Phase 3 (extensions; was "Sprints 1, 4–6")

| Sprint | Work | A100 h |
|---|---|---|
| 3a · Labels + scale | Teacher throughput test; CE ensemble over training pools (≈ 12); dense negatives over 8.8M (3); distillation and 8.8M training × 2 seeds vs the Phase 2 headline, with a distilled pointwise control (≈ 22) | 37 |
| 3b · Finals | 40k steps: LayaRanker × 3, labels-only × 2, pointwise × 2, leave-one-out per kept part | 231 |
| 3c · Bridge + RLCD | Hybrid first stage (3), RLCD under the calibration gate (8), seed ensemble | 11 |
| 3d · Evaluation | All benchmarks, latency/memory, calibration, decision F1, risk–coverage of the final systems | 25 |
| | **Phase 3 total** | **304** |

## Budget (500 A100 h)

| | A100 h |
|---|---|
| Used through Phase 1 (stages 0–4 + eval-only jobs) | ≈ 34 |
| Phase 2 (LoRA path; +23 if full fine-tuning wins) | ≈ 112 |
| Phase 3 | ≈ 304 |
| **Total / margin** | **≈ 450 / 50 (27 with the full-FT contingency)** |

## Risks

- **LayaRanker may not beat bge-reranker-base on DL20.** The report then says so; the contribution is calibrated probabilities, abstention, matched candidate-attention evidence and cost. Phase 3's teacher labels are the next lever.
- **Val overfitting across ~10 configurations:** mitigated by reporting only on sets never used for selection and by the 3-seed headline.
- **Cross-fitted DL calibration uses 43 + 54 queries:** small; reported with bootstrap intervals.
