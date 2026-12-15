# LayaRanker-Q: goal, design, results so far, open problems

*NYU CS 6913 Project 16 (Mitran Ramesh Kumar, Sanchusri Kavitha Babu). State on 13 Dec 2026, after phase 2 of 4.*

This document is for a reviewer who will suggest what to change before the remaining runs. It covers:
- the goal and constraints (§1);
- the full architecture (§2) and the decided training method (§3);
- every experiment (§4) and the measured results (§5);
- the problems we see (§6), what is running now (§7), and the questions where suggestions would help most (§8).

All numbers come from the phase 2 result files unless marked otherwise.

---

## 1. Goal and constraints

**Research question (from the proposal).** Can a strong frozen reranker become a *candidate-aware decision model* without changing its ranking? A small head reads all candidates of a query at once and outputs calibrated relevance, whether the pool is answerable, how many results to return, and when to abstain.

**What is graded.** This is a course project; the aim is good marks, not state of the art. That means:
- covering the proposal (the primary tests, the matched controls, the teacher and RLCD extensions);
- honest statistics;
- a clear report and slides with analysis.

Negative results are acceptable if they are measured and explained.

**Fixed design rules (set by the team; please do not suggest breaking them):**
- **The rerankers are the backbones.** They are frozen; only the head trains, and the ranking always comes from the reranker's raw score.
- **Laya never acts as a backbone or relevance teacher.** It is a fine-tuned decision model. It teaches only *decision behaviour*:
  - answer or abstain;
  - how many passages are relevant;
  - where to cut the ranked list.
- **The other rerankers form a separate teacher arm.** They teach the same behaviour from their calibrated probabilities. A student never learns from its own reranker.
- **Every improvement must be tested.** It is kept only if validation improves.
- **No MS MARCO text is published.** Feature caches stay private.

**Time and compute.**
- Own experiment freeze 13 Dec, own report deadline 18 Dec, course deadline 20 Dec.
- About 10–15 A100 hours remain of the team's ~100 h (approximate). GPU jobs that hold an A100 at low utilisation get killed by the cluster after about 2 h.
- Head training runs on a CPU partition (24 cores, 24 GB nodes) with memory-mapped caches. One training job takes about 1 h there and costs no GPU hours.

---

## 2. Architecture (decided and implemented)

### 2.1 Pipeline

```text
Query
  → BM25 top-100 candidates (course index)
  → frozen reranker (cross-encoder), run once per (query, passage) pair on the A100 and cached as float16:
        r_i  raw relevance score (e.g. Qwen: yes − no logit difference with the official prompt)
        h_i  pooled pair vector (1024 for Ettin-400m / BGE-M3, 2560 for Qwen-4B, …)
  ├─ ranking: sort by r_i, ties broken by passage id. The head never changes it (except the rankers, §2.4).
  └─ decision head (QHead) on the top-32 rows by r_i (WINDOW = 32 = the largest training pool)
        → per-pool outputs α (slope, > 0), β (shift), s (set logit)
        → probabilities, count, cutoff, abstention, sets, triage (§2.5)
```

### 2.2 Backbones

Eight cached rerankers, plus two stacks:

| Backbone | Raw seldev MRR@10 | Pairs/s (A100) | Role |
|---|---|---|---|
| Ettin-reranker-400m | **0.670** | 735 | Picked by the stage 0 screen (highest MRR); main backbone |
| Ettin-reranker-1b | 0.663 | 436 | Other backbone; reranker teacher |
| Ettin-reranker-150m | 0.659 | 1180 | Other backbone; reranker teacher |
| BGE-reranker-v2-m3 | 0.656 | 1042 | Other backbone; part of stack 2 |
| GTE-reranker-ModernBERT-base | 0.642 | 1154 | Other backbone |
| Qwen3-Reranker-4B | 0.637 | 93 | Second main backbone; part of stack 1 |
| Qwen3-Reranker-8B | 0.632 | 61 | Other backbone; reranker teacher |
| Qwen3-Reranker-0.6B | 0.621 | 315 | Other backbone; reranker teacher |

**Stacked backbones** combine two rerankers into one feature vector per pair: h = [h_A ; h_B ; z_B].
- z_B is B's score, standardised with calib mean and std.
- The ranking and r_i come from A, so the ranking is still A's.
- Stack 1 = Ettin-400m + Qwen3-4B. Stack 2 = Ettin-400m + BGE-M3 (added after phase 1 showed BGE-M3 is the best single backbone for decisions).

### 2.3 Decision head (QHead)

**Inputs per candidate:**
- h_i;
- the standardised score (r_i − mean) / std, using the training-set mean and std;
- anchored variant only: rank fraction in the pool, and the standardised gap to the next score.

**Body.** A linear projection to width w, then one pre-norm transformer block whose sequence axis is the candidate set.
- Multi-head self-attention with a padding mask; no position embeddings, so it is permutation-invariant.
- Then a feed-forward network; dropout 0.1.
- A learned **[SET]** token is appended and attends to every candidate.

**Pool outputs.** pool_out = Linear([SET output ; log n_valid]) → (α_raw, β, s), with α = softplus(α_raw).
- pool_out's weight is zero-initialised and its bias set to the **Platt start**: a global Platt fit (α0, β0) of r on training labels, and s0 = logit(training pool-positive rate).
- **So at step 0 every head is exactly "raw + Platt + pool prior".**

**Per-passage probabilities.**
- Auxiliary logit z_i = α r_i + β, and b_i = σ(z_i).
- α > 0, so b_i is increasing in r_i: the head can recalibrate per pool but cannot reorder.

**Hurdle versus independent:**
- **Hurdle arms.** a = σ(s) = P(pool holds ≥ 1 relevant passage), u = 1 − ∏(1 − b_j), and p_i = a·b_i / u.
  - P(K = 0) = 1 − a.
  - Otherwise the count follows the independent model conditioned on K ≥ 1.
  - p_i ≤ a, and the order of r_i is kept.
- **Independent arms.** a := u and p_i := b_i.
- **Numerics.** log1p / expm1 / log1mexp; a "trainer v2" fix made these gradient-safe after v1 heads went NaN.

**Variants:**

| Variant | Width / heads / FFN / blocks | Difference |
|---|---|---|
| attn_hurdle | 256 / 4 / 1024 / 1 | Proposal design (hurdle) |
| ffn_hurdle | 256 / – / 1024 / 1 | Attention replaced by a parameter-matched FFN (each passage alone); pool = masked mean + [SET] vector |
| attn_indep | 256 / 4 / 1024 / 1 | No hurdle |
| ffn_indep | 256 / – / 1024 / 1 | No hurdle, no attention |
| attn_hurdle_b2 | 256 / 4 / 1024 / 2 | Depth ablation |
| attn_hurdle_score | 256 / 4 / 1024 / 1 | h_i zeroed (scores only) |
| attn_indep_dec | 256 / 4 / 1024 / 1 | + expected-F1 decision loss (§3.2) |
| attn_indep_dec_xl | 512 / 8 / 2048 / 2 | Head scaling (~8× parameters) |
| **attn_anchor_dec (FINAL)** | **64 / 2 / 256 / 1** | Decision loss + pool-shape inputs + L2 anchor: λ·(‖W_pool_out‖² + ‖b_pool_out − b_Platt‖²), λ ∈ {0.1, 1.0} |
| attn_rank, attn_rank_rcr | 256 / 4 / 1024 / 1 | May reorder (§2.4) |

Every variant also has a small grade branch: logits of P(g = 1 | g < 2) and P(g = 3 | g ≥ 2). It is unused in the main results.

**Why the anchored head.**
- Phase 1 showed every trained head drifting away from a Platt start that was already well calibrated, and overfitting after about 100–200 steps.
- The bottleneck, the anchor and the shape features make every correction to Platt pay for itself in the training loss.

### 2.4 Rankers (the only heads that may reorder)

- **attn_rank.** r'_i = r_i + r_std · w·o_i, a zero-initialised residual on the reranker score, trained with an extra listwise softmax loss. The hurdle uses r'.
- **attn_rank_rcr.** The same, with a regression-compatible listwise loss on log b_i (Bai et al. 2023).
- **Ranking by vote.** Considered and tested on CPU; it lost to Ettin-400m alone on seldev MRR@10 (0.661 vs 0.670), so no vote-taught ranker is trained. Votes are only compared in the report (R1 / R2).

### 2.5 Post-hoc calibration and the deployed response

**Post-hoc calibration.**
- Fit on calib: a shift δ_b on the auxiliary logit (and δ_a on the set logit for hurdle arms), minimising passage BCE + pool BCE with the same weak-label scheme as training.
- Optionally a temperature (scale) as well; it is used only if it wins on seldev.

**Model folder (`rerank qbundle`).**
- A seed ensemble of one trained stage: head logits averaged across seeds.
- The calibration above.
- Backbone config; for stacks, both rerankers run live.

**Response (`rerank qdecide`): six core outputs, each with held-out checks in `decisions_eval.json`:**
1. **Ranking.** The reranker's order.
2. **Relevance.** Calibrated p_i, with a Venn–Abers interval.
3. **Answerability.** P(any relevant), with an action: SERVE_DIRECT_ANSWER, SERVE_LIST or ABSTAIN.
4. **Cutoff.** k* = argmax over k ∈ 0..10 of expected F1 for the top-k prefix. EF1(k) = 2 Σ_{i≤k} p_i / (k + Σ p_i), and EF1(0) = 1 − a, so k = 0 means abstain.
5. **Guaranteed set.** A split-conformal return set at 90% coverage, fitted on calib.
6. **Triage.** Accept / defer / reject per passage (Chow's rule, defer cost 0.2).

---

## 3. Training method (decided and implemented)

### 3.1 Data and pools

| Split | Use |
|---|---|
| qtrain | 12k MS MARCO train queries (recorded seed) × BM25 top-100, cached |
| qtrain58 | All 58k training queries (scaling check) |
| calib | Post-hoc intercepts; Platt baseline fit |
| seldev | Model selection only |
| dev | Held-out MS MARCO proxy (MRR@10, F1 proxy) |
| dl19, dl20 | Held-out test: dense graded judgments, relevant = grade ≥ 2. Fully judged subpools for F1 / count; zero-relevant counterfactual pools for abstention |
| x-* | Transfer pools: BEIR SciFact, TREC-COVID, FreshStack, BRIGHT; plus dense / hybrid pools and depth 20 / 50 |

**Training pools.** Each step samples 64 queries.
- For each query, a nested pool of size 16 or 32: keep the judged positives and sample distractors.
- With probability 0.5, a matched **p0 / p1 pair** is added:
  - p0 removes the known positives, giving an unanswerable pool with a weak label.
  - p1 drops the same number of distractors, so pool size can't reveal which pool lost its positives.

**Weak labels.**
- Judged positives get weight 1.
- Unjudged passages are weak negatives with weight 0.2.
- Unjudged passages in a pool's raw top 3 are masked from the loss but stay visible to attention.
- The set label is 1 for ordinary / p1 pools with a judged positive and 0 for p0 pools (weight 0.2).

### 3.2 Stage 1: labels-only training (every variant, every backbone)

**Loss.**
- 1.0 × BCE on p_i.
- 0.5 × BCE on a (the set probability).
- 0.25 × hurdle NLL of the observed positives: −[log a − log u + Σ_{i∈J+} log b_i].
- Decision variants add 1.0 × the **Choppy-style expected-F1 loss** (Bahri et al. 2020): π = softmax over k = 0..n of EF1(k) / τ, with τ = 0.05, and loss = −Σ_k π_k · F1_true(k).
- Anchored head: + λ · anchor penalty.
- Rankers add a listwise loss.

**Optimiser.**
- AdamW, weight decay 0.05, gradient clip 1.0, 3000 steps.
- Learning rates {1e-4, 3e-4}; the anchored head sweeps λ ∈ {0.1, 1.0} as well.
- 5 seeds (13–17).
- Steps with a non-finite gradient are skipped and counted.

**Selection (on seldev).**
- Evaluate at steps {0, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000}.
- **The rule depends on the head type:**
  - hurdle / independent heads: lowest seldev passage Brier, F1 breaks ties;
  - decision heads (indep_dec, xl, anchor_dec, and their teaching runs): highest seldev expected-F1, Brier breaks ties;
  - rankers: highest seldev MRR@10.
- The learning rate (and λ) is chosen by the same rule.
- Step 0, the Platt start, is eligible in Stage 1.

### 3.3 Stage 2: teaching decision behaviour (never relevance)

**Teachers.**
- **Laya** (`convaiinnovations/laya`) and **Laya Typed Decisions**, at pinned revisions.
  - They are scored offline in their native question formats: a yes/no "does the passage answer the query" question, and a 4-level relevance scale.
  - Scoring runs on qtrain / qtrain58 / calib / seldev / transfer pools.
  - A screen on calib / seldev decides eligibility: a teacher must beat a constant-rate baseline and discriminate. Eligible teachers' calibrated probabilities are averaged into q_i.
- **Reranker teachers** (the separate arm): the other screened rerankers' calibrated probabilities, averaged. The student's own reranker(s) are excluded.

**Behaviour loss (decision heads).** It uses only pool-level decisions computed from the teacher's q_i on the *student's* ranking:
- **answer:** BCE(a_student, a_teacher), with a_teacher = 1 − ∏(1 − q_i); weight 0.5;
- **count:** (log1p Σ p_i − log1p Σ q_i)², weight 0.25;
- **cut:** KL(π_teacher ‖ π_student) over k = 0..n, π = softmax(EF1 / τ); weight 1.0.

q_i is raised to 1 on judged positives, and the labels-only losses stay on. Laya never supplies per-passage relevance targets.

**Runs.** Each continues a Stage 1 seed for 2000 steps:

| Run | Head | Teacher |
|---|---|---|
| distill | attn_hurdle | Laya |
| cont | attn_hurdle | none (matched control) |
| distill_dec | attn_indep_dec | Laya |
| distill_rr | attn_indep_dec | Rerankers |
| cont_dec | attn_indep_dec | none (matched control) |
| distill_dec-anc / distill_rr-anc / cont_dec-anc | attn_anchor_dec (final) | Laya / rerankers / none — new in phase 3, every backbone |
| distill_dec-xl / cont_dec-xl | attn_indep_dec_xl | Laya / none — stacks only |

**Selection.**
- Decision-head teaching selects the best seldev step *after* the start (≥ 50). With step 0 eligible, every seed kept its start, so a no-change result would have looked like "teaching doesn't help".
- A continued anchored head keeps its anchor point and its λ.

**Validation gate.** A run is "promoted" if seldev Brier improves without F1 dropping more than 0.002, or F1 improves without Brier rising more than 0.0005. The result is reported either way.

### 3.4 Stage 3: RLCD-style refinement (hurdle head)

- Start from distill if it passes the gate, otherwise from labels.
- Per pool, draw K = 4 Gaussian perturbations (σ = 0.15) of β and the set logit.
- Reward = −(passage Brier + set Brier) on the training targets.
- REINFORCE with a leave-one-out baseline, plus a KL penalty to the starting policy (weight 0.1).
- The supervised loss stays on. 1000 steps, against a matched deterministic continuation (rcont).

### 3.5 Deployment choices

| Choice | Decision |
|---|---|
| Final head | attn_anchor_dec (was xl until phase 2; see §5.3 and §6.4) |
| Final teacher | Laya |
| Ensemble | Seed ensemble of 5 heads |
| Calibration | calib intercepts, plus a temperature if it wins on seldev |
| Final backbone | Stack 1 for the headline (stack 2 still training); single backbones reported too |
| Model folder | distill_dec-anc-ens per backbone |

### 3.6 Engineering

- **Caches.** Features are cached once on the A100: the 12k qtrain sample, the 58k sample and every eval split for all 8 backbones.
- **Head training on CPU.** Every head, teaching and report job runs on a CPU partition (24 cores, 24 GB), with memory-mapped caches; results are bit-identical to GPU-RAM loading. Head jobs on the A100 were being killed by the cluster's idle-GPU policy, about 2 h in.
- **Resume.** Jobs resume: finished models are reused, and jobs that finished on older code are redone.

---

## 4. Experiments

**Statistics.**
- All tests use paired query bootstrap CIs and paired permutation p-values.
- They pool DL19 + DL20 (97 queries).
- Each test is seed-averaged per query.
- F1 is query-macro expected-F1 on fully judged DL subpools.
- Brier is over judged DL pairs.
- T1 and T2 are the pre-registered primaries (Holm); everything else is secondary.

| Id | Comparison | Question |
|---|---|---|
| T1 | attn_hurdle vs ffn_hurdle, Brier | Do candidate interactions help calibration? |
| T2 | attn_hurdle vs attn_indep, F1 | Does modelling answerability (hurdle) help decisions? |
| A1 / A2 | 2 blocks; scores only vs vectors | Ablations |
| A3 | attn_indep vs ffn_indep, Brier | Attention without the hurdle |
| A4 | attn_indep_dec vs attn_indep, F1 | Does the expected-F1 cut loss help? |
| A5 | attn_rank_rcr vs attn_rank, Brier | Ranker calibration |
| A6 / A15 | Laya teaching vs continuation (decision head): F1 / count error | Does Laya's behaviour teaching help? |
| A7 | xl vs indep_dec, F1 | Head scaling |
| A8 / A9 | Seed ensemble vs single head | Ensembling |
| A10 / A11 | Reranker teacher vs continuation; Laya vs reranker teacher | Second teacher arm |
| A12 / A13 | Temperature + shift vs shift only | Two-parameter recalibration |
| A14 | Laya teaching the xl head on the stack | |
| A16 / A17 | attn_anchor_dec vs attn_indep_dec: F1 / Brier | Does anchoring to the Platt start help? |
| A18–A21 | Laya / reranker teacher on the anchored head: F1 / Brier | **New for phase 3** |
| S1 / S2 | Stacked decision head vs Ettin's own: Brier / F1 | Does adding a second reranker's features help? |
| F1–F4 | Final ensemble vs raw + Platt; vs the simplest head: Brier / F1 | **Bottom line** |
| R1 / R2 | Vote of 6 or 2 rerankers vs the single reranker: nDCG@10 (DL), MRR@10 (dev) | Ranking by voting |

**Literature baselines (computed, CPU):**
- raw + Platt and raw + isotonic;
- best fixed k and oracle k for list truncation;
- reference-free abstention signals: top score, margin, spread;
- split-conformal sets;
- the Murphy decomposition of Brier.

**Not yet run (phase 3/4):**
- teaching on the anchored head everywhere;
- transfer to BEIR, FreshStack and BRIGHT;
- depth 20/50, dense/hybrid pools and shuffle checks (`apply`);
- teaching on the other backbones and on qtrain58;
- stack 2.

---

## 5. Results so far

### 5.1 Validation (seldev, MS MARCO sparse labels), 5-seed means

| Backbone | hurdle (= Platt start) Brier / F1 | indep_dec | xl | **anchor_dec** |
|---|---|---|---|---|
| Ettin-400m | 0.00557 / 0.555 | 0.00624 / 0.612 | 0.00625 / 0.611 | **0.00581** / 0.599 |
| Ettin-1B | 0.00554 / 0.554 | 0.00623 / 0.616 | 0.00624 / 0.620 | **0.00588** / 0.601 |
| Ettin-150m | 0.00557 / 0.557 | 0.00612 / 0.611 | 0.00614 / 0.617 | **0.00571** / 0.601 |
| BGE-M3 | 0.00520 / 0.567 | 0.00609 / 0.617 | 0.00628 / 0.619 | **0.00575** / 0.616 |
| GTE | 0.00578 / 0.562 | 0.00648 / 0.605 | 0.00644 / 0.608 | **0.00585** / 0.605 |
| Qwen3-0.6B | 0.00645 / 0.508 | 0.00704 / 0.570 | 0.00710 / 0.570 | **0.00674** / 0.555 |
| Qwen3-4B | 0.00646 / 0.527 | 0.00682 / 0.588 | 0.00705 / 0.591 | **0.00666** / 0.584 |
| Qwen3-8B | 0.00746 / 0.523 | 0.00720 / 0.596 | 0.00698 / 0.595 | **0.00698** / 0.592 |
| Stack 1 | 0.00557 / 0.555 | 0.00627 / 0.610 | 0.00623 / 0.618 | **0.00587** / 0.601 |

What this table shows:
- **The hurdle heads never move off their Platt start.** On every backbone, labels-only training picks step 0. They have the best Brier only because Platt is already well calibrated on MS MARCO.
- **Decision heads trade Brier for F1.** F1 is about +0.05 over the start, while Brier gets worse.
- **The anchored head has the best Brier among trained decision heads on all 9 backbones.** Its seldev F1 is about 0.01 lower.
- **Qwen backbones decide worse** even though they are large. The Ettin models and BGE-M3 are best.
- **qtrain58 adds nothing.** Ettin indep_dec scores 0.608 vs 0.612; Qwen-4B 0.591 vs 0.588.

### 5.2 Teaching (seldev, 5 seeds; teaching vs matched continuation)

| Backbone | Head | Teacher | Brier: teacher vs continuation | F1: teacher vs continuation |
|---|---|---|---|---|
| Stack 1 | hurdle | Laya | **0.00500** vs 0.00557 | **0.592** vs 0.555 |
| Ettin-400m | hurdle | Laya | **0.00502** vs 0.00557 | **0.592** vs 0.555 |
| Qwen-4B | hurdle | Laya | **0.00583** vs 0.00646 | 0.532 vs 0.527 |
| Stack 1 | indep_dec | Laya | **0.00575** vs 0.00628 | 0.602 vs **0.612** |
| Stack 1 | indep_dec | rerankers | 0.00594 vs 0.00628 | 0.602 vs 0.612 |
| Stack 1 | xl | Laya | 0.00599 vs 0.00620 | 0.608 vs 0.615 |
| Qwen-4B | indep_dec | Laya | **0.00623** vs 0.00667 | 0.572 vs 0.591 |

**RLCD adds nothing.** It keeps its start on every backbone.

### 5.3 Held-out tests on TREC DL (pooled DL19 + DL20, 97 queries)

Δ is a − b. For F1, positive favours a; for Brier, negative favours a.

| Test | Stack 1 | Qwen-4B | Ettin-400m |
|---|---|---|---|
| T1 attn vs ffn hurdle (Brier) | 0 (both at Platt start) | 0 | 0 |
| T2 hurdle vs indep (F1) | **+0.036** (p 0.003) | **+0.073** (p < 0.001) | **+0.048** (p < 0.001) |
| A3 attn vs ffn indep (Brier) | **−0.016** (p < 0.001) | **−0.021** | **−0.019** |
| A4 decision loss (F1) | −0.017 (p 0.08) | **−0.027** (p < 0.001) | **−0.026** (p < 0.001) |
| A6 Laya teaching, indep_dec (F1) | +0.004 (n.s.) | **+0.032** (p < 0.001) | old run, being redone |
| A7 xl vs indep_dec (F1) | **−0.023** (p < 0.001) | **+0.011** (p 0.01) | **−0.009** (p 0.005) |
| A10 reranker teacher (F1) | **+0.016** (p < 0.001) | **+0.036** | — |
| A11 Laya vs reranker teacher (F1) | **−0.012** (p < 0.001) | −0.004 (p 0.03) | — |
| A12 / A13 temperature (Brier / F1) | **−0.003 / +0.014** | **−0.005 / +0.023** | **−0.004 / +0.019** |
| A14 Laya on xl (F1) | **+0.019** (p < 0.001) | — | — |
| A16 anchored vs indep_dec (F1) | **+0.035** (p < 0.001) | **+0.016** (p < 0.001) | **+0.037** (p < 0.001) |
| A17 anchored vs indep_dec (Brier) | **−0.003** (p < 0.001) | **−0.004** (p < 0.001) | **−0.003** (p 0.002) |
| S1 / S2 stack vs Ettin alone (Brier / F1) | **−0.007 / +0.021** | — | — |
| **F1 final vs raw + Platt (Brier)** | **+0.038 (worse)** (p < 0.001) | — | — |
| **F2 final vs raw + Platt (F1)** | **−0.094 (worse)** (p < 0.001) | — | — |
| R1 vote of 6 vs reranker | nDCG@10 +0.003 (n.s.); dev MRR@10 −0.009 | dev +0.022 | — |

F1 and F2 above used the old final (xl head, Laya-taught, seed ensemble).

### 5.4 The bottom line: trained heads lose to raw + Platt on TREC DL

Decision table on DL subpools: expected-F1 return, DL19 / DL20, seed ensembles.

| Model | Ettin-400m | Qwen-4B | Stack 1 | Abstains on zero-relevant pools (stack, DL19 / 20) | seldev F1 (proxy) |
|---|---|---|---|---|---|
| raw + Platt | **0.445 / 0.529** | **0.456 / 0.517** | **0.445 / 0.529** | 0.44 / 0.17 | 0.537 |
| hurdle (= Platt start + pool prior) | 0.419 / 0.503 | 0.458 / 0.496 | 0.419 / 0.503 | 0.00 / 0.00 | 0.555 |
| indep_dec | 0.370 / 0.415 | 0.330 / 0.431 | 0.360 / 0.441 | 0.29 / 0.07 | 0.612 |
| anchor_dec | 0.390 / 0.459 | 0.339 / 0.435 | 0.395 / 0.484 | 0.37 / 0.17 | 0.600 |
| old final (xl + Laya) | — | — | 0.364 / 0.425 | 0.15 / 0.04 | 0.604 |

DL Brier tells the same story. On the stack, source-calibrated DL19 / DL20 Brier is 0.207 / 0.108 for raw + Platt against 0.266 / 0.133 for anchor_dec.

**Our reading.**
- On MS MARCO, the heads are clearly better than raw + Platt: seldev and dev F1 0.60–0.63 vs 0.52–0.54.
- On TREC DL they are clearly worse.
- MS MARCO has about one judged positive per query. DL has many relevant passages per query.
- So the heads learn "about one relevant passage, cut early", which is right for sparse labels and wrong for dense ones. Count MAE on DL subpools rises from 14.2 (Platt) to about 18.3 (heads), so they under-predict the count.
- The anchor reduces the damage but does not remove it.
- Laya teaching on the hurdle head improves seldev, but its DL F1 drops (0.407 / 0.473 vs 0.419 / 0.503).

### 5.5 Other measured facts

- **Temperature recalibration on calib helps every head on DL** (A12 / A13).
- **Ranking:** no vote or learnt fusion beats the single best reranker (R1 / R2; candidate-aware rankers lose on MRR).
- **Data volume is not the bottleneck:** 58k training queries change nothing.
- **Cost:** CPU training is as fast as on the A100. A full backbone job (10 arms × 5 seeds, or the full teaching set) takes about 1 h on 24 cores.

---

## 6. Problems we see

1. **Label-density shift.** Training labels (sparse MS MARCO) and the held-out test (dense TREC DL) disagree about how many passages are relevant. Every pool-level learned quantity (count, cutoff, answerability) transfers badly. This is the main threat to the project's conclusion.
2. **Selection on a biased proxy.** Decision heads are selected on seldev F1. That rewards cutting early, which DL punishes. Selecting on seldev Brier tracks DL better but keeps the Platt start.
3. **The hurdle heads never train.** The proposal's main design (attn_hurdle) always keeps its initialisation under labels-only training. So T1 compares two identical Platt starts (Δ = 0). T2 then compares "Platt + pool prior" against a trained independent head. The primary tests therefore say little about the architecture itself.
4. **The final-head choice is partly test-informed.** We switched to the anchored head after seeing A16 / A17 on DL. It is also justified on validation (best seldev Brier on 9/9 backbones), and the report says so. But the F tests on the new final are no longer fully pre-registered.
5. **Laya's teaching signal comes from a model fine-tuned on MS MARCO-style data.** It probably inherits the same sparse-label prior. The reranker teachers beat it (A11).

---

## 7. Running now and next (phase 3/4, all on CPU)

- **Teaching rerun on Ettin-400m, Qwen-4B and stack 1.** Includes the anchored head: Laya, rerankers, continuation (A18–A21). Finished runs are reused.
- **`apply` on stack 1, Ettin-400m and Qwen-4B:**
  - transfer to BEIR (SciFact, TREC-COVID), FreshStack and BRIGHT;
  - depth 20/50, dense/hybrid pools, shuffle invariance;
  - the final model folder `distill_dec-anc-ens`.
- **Teaching on the other backbones and on qtrain58; stack 2 heads and teaching.**
- **Phase 4:** `apply` on all other backbones.

No new GPU work is planned except the running Qwen-8B qtrain58 cache.

---

## 8. Where suggestions would help most

1. **The label-density shift (§5.4, §6.1).** What is the most defensible fix inside the rules?
   - Ideas we have: fit the post-hoc intercepts or temperature on a dense-label split, e.g. cross-fit DL19 → DL20 (already reported as a diagnostic: DL20 Brier 0.117 for anchor_dec vs 0.124 for Platt). Or make "how many relevant" a separate, explicitly domain-calibrated quantity. Or use Laya's count prediction only as a prior.
   - Must stay CPU-only and finish by 16–17 Dec.
2. **Is it right to report "the head beats Platt in-domain but not on dense-label transfer" as the main finding?** Or is there a cheap experiment that turns it into a positive result?
3. **The hurdle heads that never train (§6.3).** Should T1 / T2 be re-specified (e.g. compare at a fixed step, or after teaching)? Or reported as is, with the diagnostic?
4. **The selection rule.** Decision heads are selected on seldev F1 and the others on seldev Brier. Should that become Brier for all heads, a composite, or selection on dev?
5. **Report framing.** Which 3–4 results should lead the report and slides for a course audience?
