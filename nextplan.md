# Next plan: a decision layer that learns *how many* are relevant

*13 Dec 2026. Builds on [replan.md](replan.md) and the review of [plan.md](plan.md). Phase 3 (already prepared) keeps running as comparison rows. Everything below is CPU-only.*

## 1. Where the headroom is (measured today, Ettin-400m, no head)

Setup:
- Frozen Ettin-400m scores on TREC DL judged subpools, binary relevance = grade ≥ 2.
- Cutoff by exact expected F1, capped at 10.
- Platt is fitted on calib. "Adapted" means one logit offset fitted on the *other* DL year, by query-mean passage log loss.

| Policy | DL19 F1 | DL20 F1 | Count MAE (19 / 20) |
|---|---|---|---|
| Fixed top 10 | 0.454 | 0.512 | — |
| Platt (calib) | 0.249 | 0.296 | 20.0 / 10.8 |
| Platt + calib log-loss shift (+0.25) | 0.276 | 0.350 | 19.4 / 10.5 |
| Platt + the report's weak-label source shift (+1.8) | 0.445 | 0.529 | — |
| Current anchored head (stack, ensemble) | 0.395 | 0.484 | — |
| **Platt + one offset from the other DL year** | **0.466** | **0.555** | 12.1 / 7.6 |
| Same, plus the best *global* scale with the count held fixed | 0.482 | 0.554 | — |
| Ceiling: best *per-query* scale, count held (replan's knob, perfect knowledge) | 0.509 | 0.560 | — |
| **Ceiling: best per-query count shift** | **0.532** | **0.616** | — |
| Oracle cutoff | 0.544 | 0.636 | — |

What the table shows:

1. **Most of the gap is calibration to the target's density.** One offset from the other DL year adds about +0.19 / +0.20 F1 over calib Platt, and beats fixed top 10.
2. **What's left is per-query *count*, not concentration.**
   - Even with perfect per-query knowledge, a concentration-only head (replan §3) gains at most +0.04 on DL19 and +0.005 on DL20 over adapted Platt.
   - A per-query count shift gains up to +0.066 / +0.061.
3. **MS MARCO labels can't teach count.** 9,466 training pools have one marked positive and 52 have two. A count signal has to come from somewhere else. That is exactly the "how many are relevant" behaviour that Laya is allowed to teach.

## 2. What I keep from replan.md, and what I change

**Keep:**
- Start every new head exactly at the reference: corrections are zero-initialised, so the new head starts as Platt.
- Ranking is untouched: one positive scale and shift per query.
- A single cutoff rule everywhere: exact expected F1, k = 0..10. It is used for training-time selection, reports and serving. The Choppy surrogate stays only for the old rows.
- Concentration via a bounded scale s_q ∈ [0.5, 2] with the expected count held fixed, trained with the conditional-Bernoulli loss.
- Adaptation as separate rows, DL19→DL20 and DL20→DL19. The same offset goes to Platt and to the head. The source-only results stay as they are.
- Both Platt rows, under distinct names. T1 / T2 unchanged and disclosed.

**Change:**
- **Concentration-only becomes the first arm, not the main bet.** Its measured ceiling is small. The main new experiment is a **count correction** supervised by teachers.
- **Each output gets its own supervision, and is selected on its own held-out loss.** Selecting on sparse seldev F1 is what rewarded cutting early and hurt DL. Realised F1 is reported, not used for selection. A Brier guard (no worse than the reference) stays.

## 3. Architecture: a larger head whose probability corrections stay constrained

**Principle (from the second review).** Give the representation capacity, but keep its effect on probabilities constrained:
- Every correction starts at zero, so step 0 is exactly Platt.
- Slopes stay positive, so the ranking is untouched.
- Count and answerability are supervised separately.

```text
frozen reranker → h_i (cached vectors), r_i
reference: z⁰_i = A·r_i + B + δ                     Platt (+ source shift; + δ_D in adaptation rows)
top-32 candidates → projection (512) [h_i, standardised r_i, rank fraction, gap to next]
   → transformer block 1 (8 heads, FFN 2048): candidate interactions
   → transformer block 2: contextual relations (redundancy, competing answers)
   → transformer block 3: pool-level reasoning
   → attention pooling + [SET] → shared decision MLP (512)
        ├─ relevance branch:     s_q ∈ [0.5, 2] concentration, count held by the solved offset c_q
        ├─ count branch:         Δc_q, z¹ = z⁰ + Δc_q          (how many are relevant)
        └─ answerability branch: Δa_q, a = σ(logit a(z¹) + Δa_q)
   p_i = a·σ(s_q z¹_i + c_q)/u   → exact expected-F1 cutoff k ∈ 0..10 → the six core outputs
```

- The last layer of each branch is zero-initialised, plus an L2 anchor on the corrections (the anchored head's idea, now on three scalars).
- Each branch has its own loss and its own selection criterion (§4).

**Head sizes compared (same objective, same data):**

| Size | Width × blocks | Parameters (Ettin / stack) | Role |
|---|---|---|---|
| S | 64 × 1 | 0.12M / 0.18M | Phase 2's anchored head as a reference row |
| M | 256 × 2 | ~2.4M / 2.7M | |
| L | 512 × 2 | ~6.8M / 7.3M | |
| **XL (flagship)** | **512 × 3** | **~10–11M / ~11.5M** | Main candidate |
| MLP control | 512 wide, no attention, parameter-matched to XL | ~10M | Does attention matter? |
| Global scale | 1 parameter | — | Is one global rescaling enough? |

Validation picks the size. The report shows a capacity curve (parameters against train loss, validation and DL test).

## 4. Labels: where the dense supervision comes from

Phase 2's limit was the labels: 9,466 of 12,000 training pools have exactly one marked positive. There are three ways to fix that, in order of value.

| Source | What it is | Size | Used for |
|---|---|---|---|
| **L1 · TREC DL 2021–2023 passage judgments (human, dense)** | Same MS MARCO web-search domain (corpus v2); graded 0–3 by NIST assessors, many judged passages per query | 53 (DL21) + ~76 (DL22) + ~80 (DL23) ≈ **210 queries**, tens of thousands of judged pairs (DL22 propagated to near-duplicates; we subsample to ≤ 200 per query) | **Count and answerability training, and a dense validation set.** Train on DL22 + DL23, validate on DL21. DL19/20 stay the untouched test. |
| **L2 · API decision-model labels (pseudo, dense)** | Jev + Gemini Decision 1 via OpenRouter, plus the Laya teachers already scored: per-passage probability, "any relevant", count distribution for every candidate | Jev on all 58k training pools; Gemini on the 12k | Count and answerability auxiliary targets. Down-weighted where the three disagree (agreement-filtered pseudo-labels). |
| L3 · DL19 ↔ DL20 (human, target domain) | The other test year | 43 / 54 queries | Adaptation rows only (one offset); never training |

Rules: decision behaviour only, as before.
- Teachers and pseudo-labels supervise the count and answerability branches.
- L1's human grades also supervise the relevance branch.
- Nothing trains on DL19/20, and no selection uses them.

**Why L1 matters most.** It also fixes model selection. Selecting on DL21's dense labels instead of seldev's sparse labels removes the bias that rewarded cutting early.

**Data handling.**
- DL21–23 judgments refer to MS MARCO v2 passage ids. Their text comes from the v2 passage corpus (~20 GB download on the cluster scratch; the id encodes the file and byte offset, so only judged passages are read).
- The text stays on scratch, like v1.
- Pools are the judged passages per query (like the DL19/20 judged subpools); the frozen rerankers score them once on the A100.

**Training (every size, every supervision variant):**
- AdamW, learning rates 1e-4 / 3e-4, gradient clip 1.
- 64 MS MARCO queries per step, plus 8 dense queries from L1 per step.
- Up to 2,000 steps, evaluated at 0/50/100/200/300/500/1000/1500/2000.
- 3 seeds.
- Losses per branch:
  - relevance: conditional-Bernoulli on MS MARCO marks + BCE on L1 grades ≥ 2;
  - count: log-count regression to L1 counts (weight 1) and L2 counts (0.5);
  - answerability: BCE on L1 / p0-p1 / L2.
- Selection per branch on DL21 (dense), with the guard that the seldev Brier is no worse than Platt's.

**Supervision ablation** (what each label source adds, on the flagship): (i) MS MARCO only → (ii) + L2 pseudo-labels → (iii) + L1 dense human labels → (iv) all.

## 5. Experiments

| Row | Tests |
|---|---|
| R0 references | Top-k, best fixed k, global threshold, Platt, Platt + source shift, Platt + δ_D, oracle |
| Global scale; MLP control | Is attention needed? (vs XL at matched size) |
| S / M / L / XL × supervision (iv) | Capacity curve |
| XL × supervision (i)–(iv) | Which labels matter (the main result) |
| XL (iv) teacher swap: Laya / Jev / Gemini / rerankers | Which decision teacher helps most |
| Existing rows | Anchored head, phase 2 teaching arms, T1 / T2 (historical) |

Each row is reported source-only and with adaptation in both directions.
- Paired query bootstrap on DL19 + DL20 pooled, and per year.
- Ranking identical to the backbone (checked by passage id).
- Brier / ECE, realised F1, mean k, count error and MAE, risk at matched coverage, abstention.
- Transfer (BEIR / FreshStack / BRIGHT) for the final model.

## 5b. API labels (L2) in detail: Laya, the rerankers, Jev and Gemini Decision 1

**Access.** Both API teachers are served through OpenRouter's Decisions API: `POST /api/alpha/decisions`, one OpenRouter key.
- Jev: model id `typesafe/jev-1.14`, no waitlist.
- Gemini: `google/gemini-decision-1`.
- Each request has a shared `state` (the query and the pool's passages) and typed questions (`noul` = yes/no probability, `choice` with per-option probabilities, `score`).
- Prices (OpenRouter model pages): Jev $0.042 per million input tokens, Gemini $0.10 per million; output free.

**Design.** One request per pool. The state holds the query plus the pool's top 32 passages (the head's window). The questions:
- p1..p32: "Does passage i answer the query?" (yes/no);
- any: "Does any passage answer the query?" (yes/no);
- count: "How many passages answer the query?" (choice: 0 / 1 / 2 / 3–5 / 6–10 / 11+).

These are pool-level decisions, never relevance or ranking targets for the student.

Jev runs in a slower, less accurate long-context mode above about 32 KB of text. A 32-passage pool is about 13 KB, so it stays below that limit.

**Calls and cost.** Exact pair counts; tokens measured with a Qwen3 tokenizer, so about ±20%. The whole $20 goes on labels.

| What | Calls | Input tokens | Jev ($0.042/M) | Gemini ($0.10/M) |
|---|---|---|---|---|
| Jev on all 58k training pools (≤ 32 passages) | 58,201 | ~178M | **$7.50** | — |
| Gemini on the 12k training pools | 12,000 | ~37M | — | **$3.70** |
| calib + seldev, top 32, both models | 2 × 2,000 | ~6M each | $0.26 | $0.60 |
| 1-pool billing test + retries | ~100 | ~0.5M | ~$0.05 | ~$0.05 |
| **Total** | ~72k | | **≈ $7.8** | **≈ $4.4** |

**≈ $12.2, or ≈ $14.5 with the tokenizer margin, inside the $20 budget.**
- The first call settles whether the shared state is billed once per request or once per question.
- If it's billed per question, switch to one passage per call (Jev on the 12k pools only): about $3.5 in total.
- The scorer stops itself at $18 of reported `usage.cost`.

**Arms.** Laya, Jev, Gemini and the other rerankers are teacher swaps on the flagship head, and DL21 picks the winner. Their agreement also sets the per-pool weight of the pseudo-labels.

**Data note.** This sends MS MARCO and DL passage text to OpenRouter, TypeSafe and Google. It needs the team's explicit approval; earlier, Jev was ruled out for this reason. Set OpenRouter's privacy setting to exclude providers that train on prompts.
- The scorer runs on the Mac (CPU, local text).
- It writes only probabilities keyed by query and passage id.

## 6. Phases, compute and money

| Phase | What | Where | GPU (A100 h) | CPU (job-h, 24 cores) | Money | When |
|---|---|---|---|---|---|---|
| Running | Qwen-8B cache on all 58k queries; heads on stack 2 | A100 / n2c48m24 | ~2–3 left | ~1 | — | 13 Dec |
| **P3** (pushed) | Anchored-head teaching, transfer on the 3 main backbones, teaching on the others, stack 2 | n2c48m24 | 0 | ~25 | — | 13–14 Dec |
| **P4** | Transfer on the other backbones, 58k teaching | n2c48m24 | 0 | ~16 | — | 14 Dec |
| **P5a · L1 data** | DL21–23 qrels + queries; v2 passage text for the judged ids (~20 GB download, CPU); judged pools ≤ 200 per query | n2c48m24 | 0 | ~2 | — | 14 Dec |
| **P5b · L1 features** | Frozen-reranker features on the DL21–23 pools (Ettin-400m, BGE-M3, Qwen-4B; stacks built on CPU), ~40k pairs | A100 | **~1–1.5** | ~0.5 | — | 14 Dec |
| **P5c · L2 labels** | Jev + Gemini scoring via OpenRouter: 1-pool billing test, then ~72k calls | Mac | 0 | ~4 on the Mac | **≈ $12–15** | 14 Dec |
| **P6 · new head** | Build + check on the Mac tonight; then on the cluster: S / M / L / XL + MLP + global scale, × supervision (i)–(iv), × teacher swap, × 3 seeds × 2 learning rates. Ettin-400m and stack 1 first; the winner on BGE-M3 and stack 2 | Mac, then n2c48m24 | 0 | ~2 on the Mac; **~30–35** on the cluster | — | 14–15 Dec |
| **P7 · freeze** | Final model folders, offline vs live replay, adaptation rows, transfer of the final model, reports, pack | n2c48m24 | 0 | ~4 | — | 16 Dec |
| P8 | Report and slides | — | 0 | 0 | — | 17–18 Dec |
| **Total** | | | **≈ 4–4.5** (of ~10–15 left) | **≈ 85 job-h ≈ 2,000 core-h** | **≈ $12–15** (of $20) | |

**P6 detail.**
- XL runs take about 10–15 min per 1,000 steps on 24 cores; S about 1–2 min.
- Each configuration (size × supervision × teacher) is its own job, so they run side by side. Wall time is about 3–4 h per backbone round.
- GPU stays at 0 for the head: an A100 left mostly idle by a ~10M-parameter head is what triggered the earlier kills.

**Spare GPU (~6–10 h).** Only for the open fallback teacher Clef-flash (~4–6 h), if the API data approval is refused.

**Stop rules.**
- If the L1 download or pools aren't ready by the evening of 14 Dec, run P6 with supervision (i)–(ii) only and report L1 as not done.
- If XL loses to M and L on DL21 validation, the smaller size ships. The capacity curve is reported either way.

## 7. Report story (what leads)

1. **Bi- vs cross-encoder tradeoffs** (the course study).
2. **A fixed ranking with decisions on top.** The trained heads beat Platt on MS MARCO but lose on TREC DL.
3. **Why:** label density.
   - Top 10 beats top 1 by 0.33 F1 on DL. That gap vanishes (−0.001) if each DL query keeps one random positive (replan's check).
   - So sparse labels teach "cut early".
4. **Most of the fix is calibration.** One target offset recovers +0.2 F1.
5. **More and better labels, not a bigger head, is what moves decisions.** The supervision ablation (i)–(iv) on the flagship head and the capacity curve show which mattered, against the measured ceilings (+0.04 for concentration, +0.06 for count).
