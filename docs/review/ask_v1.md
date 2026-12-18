# Review request: LayaRanker-Q, the final plan (17 Dec 2026)

*NYU CS 6913 Project 16 (Mitran Ramesh Kumar, Sanchusri Kavitha Babu). Branch `feature/experiments`, commit 33c1e75 plus uncommitted data collection in `work/`.*

**To the reviewer.** Please read this file and write your review to **`reply.md`** in the same folder. The format is at the end (§9). Earlier context, if you need it:
- [plan.md](../history/plan.md): full design and phase 2 results (13 Dec);
- [nextplan.md](../history/nextplan.md): the count-correction plan;
- `src/rerank/q/dense.py`: the main experiment's docstring;
- [findings.md](../../findings.md): the Nov–Dec history.

Treat §1's rules as fixed. Everything else is open to challenge.

---

## 1. Goal and fixed rules

**Research question (from the proposal).** Can a strong, frozen reranker become a *candidate-aware decision model* without changing its ranking? A small head reads all candidates of a query at once and outputs:
- calibrated relevance per passage;
- whether the pool is answerable;
- how many passages are relevant;
- where to cut the list.

**Goal.** Good marks in a course project, not state of the art. That means proposal coverage, honest statistics, and a clear report and slides with analysis. Measured, explained negative results are acceptable.

**Fixed rules (set by the team):**
1. **The rerankers are frozen backbones.** Only the head trains. The ranking always comes from the reranker's raw score.
2. **Teachers teach decision behaviour only, never relevance.** This means answer or abstain, how many are relevant, and where to cut. That covers Laya, the other rerankers (a separate teacher arm), and now the API decision models.
3. **No training or selection on TREC DL19/20.** They are the held-out test.
4. **"Nothing optional."** Every improvement is tested, and kept only if validation improves.
5. **No MS MARCO text is published**, and no Mac GPU is used.

**Dates.**
- Experiment freeze: **18 Dec**.
- Submission (report + slides): **Mon 21 Dec, night**.
- The team is studying for exams until then; Claude does the CPU work.

---

## 2. Architecture (implemented)

```text
query → BM25 top-100 (course index)
      → frozen reranker, run once per (query, passage) on the A100, cached as fp16:
           r_i  raw relevance score
           h_i  pooled pair vector (1024 Ettin-400m, 2560 Qwen3-4B; stacks concatenate)
      ├─ ranking = sort by r_i (never changed by the head)
      └─ decision head on the top-32 rows by r_i
```

### Final phase 2 head: `attn_anchor_dec`

- **Inputs per candidate:** h_i, standardised r_i, rank fraction, gap to the next score.
- **Body:** a projection to 64 dims, then one pre-norm transformer block across candidates (2 heads, FFN 256, no position embeddings, so it is permutation-invariant), plus a learned [SET] token.
- **Outputs:** per-pool slope α > 0, shift β and set logit s, with p_i = σ(α r_i + β). Because α > 0, the head cannot reorder.
- **Initialisation:** the output layer is zero-initialised at a Platt start. An L2 anchor penalises moving away from it.
- **Loss:** passage BCE, set BCE, and a Choppy-style expected-F1 decision loss.
- **Response:**
  - cutoff k* = argmax of expected F1 over k = 0..10, where k = 0 means abstain;
  - a split-conformal set;
  - Chow triage.

### Main experiment from 13 Dec (`dense.py`)

This adds a larger head that corrects the logit of a reference:
- **Reference:** Platt on calib, plus **one global logit offset fitted on DL22/23**. This is the dense-label calibration.
- **Correction:** the head adds a per-candidate delta and a pool-level count shift, both zero-initialised.
- **Rows:**
  - `platt`;
  - `offset`;
  - `scoreglm`: score statistics only;
  - `ffn`: matched pooled MLP, no attention;
  - `att-256x2`, `att-512x2`, `att-512x3`;
  - `att-512x3-nocount`;
  - `att-512x3+<teacher>`: plus a teacher's expected count on its top-32 window, as a decision-behaviour target.
- **Training:** on DL22/23, 3 seeds, steps {0, 100, 300, 500}.
- **Selection:** on DL21 count MAE, guarded by passage Brier on DL21 and seldev.
- **Test:** DL19/20, paired query bootstrap against `offset`.

### Query conditioning (ablation, done 15–16 Dec)

The head never sees the query directly; the query enters only through the cross-encoder pair vectors. The ablation added query information to [SET] through a rank-16 adapter. The adapter's second weight starts at zero and is inside the anchor. Arms:
- Q0: the head unchanged;
- Q1: 6 IDF scalars;
- Q2: deranged bge-base embeddings (a control: each query gets another query's embedding);
- Q3: the query's own bge-base embedding.

Results:
- **Stack 1:** Q3 vs Q0 F1 +0.001 (n.s.); Q3 vs Q2 +0.009, 95% CI [0.0001, 0.024].
- **Ettin-400m:** the control wins (Q3 vs Q2 −0.006).
- **Seeds:** the spread across seeds is larger than any arm difference.

**Decision: keep the head query-free.** This is not yet written into findings or the report.

---

## 3. Backbones (8 cached rerankers + 2 stacks)

| Backbone | Raw seldev MRR@10 | Role |
|---|---|---|
| Ettin-reranker-400m | **0.670** | Main single backbone |
| Ettin-1b / Ettin-150m | 0.663 / 0.659 | Other backbones; reranker teachers |
| BGE-reranker-v2-m3 | 0.656 | Best single backbone for *decisions*; in stack 2 |
| GTE-reranker-ModernBERT | 0.642 | Other backbone |
| Qwen3-Reranker-4B | 0.637 | In stack 1 |
| Qwen3-Reranker-8B / 0.6B | 0.632 / 0.621 | Reranker teachers |
| **Stack 1** = Ettin-400m + Qwen3-4B features | ranking from Ettin | **Headline backbone** |
| Stack 2 = Ettin-400m + BGE-M3 | ranking from Ettin | Second stack |

The Phase 0 baseline study is on branch `feature/baseline`. It compares bi-encoders, cross-encoders and ColBERTv2 late interaction. Its best published cross-encoders set the bar our backbones are compared against.

---

## 4. Findings so far (measured)

1. **In-domain (MS MARCO seldev/dev), the trained heads beat raw + Platt.** F1 is 0.60–0.63 against 0.52–0.54.
2. **On TREC DL, every head trained on MS MARCO is worse than raw + Platt.** Stack 1 F1 on DL19/20: anchored head 0.395/0.484 against Platt with the weak-label source shift at 0.445/0.529.
   - Cause: **label-density shift**. MS MARCO has about 0.8 judged positives per query; DL has many. The heads learn "about one relevant passage, cut early".
3. **Most of the gap is calibration to the target's density** (nextplan §1, Ettin-400m):
   - one logit offset fitted on the *other* DL year: F1 0.466/0.555, against 0.249/0.296 for calib-only Platt;
   - perfect per-query **count** correction: 0.532/0.616;
   - perfect per-query concentration only: about +0.04 at most.

   So the remaining headroom is **per-query count**.
4. **MS MARCO labels cannot teach count** (9,466 one-positive pools, 52 two-positive). The count signal has to come from dense labels (DL21–23) or from teachers.
5. **Other results:**
   - temperature recalibration helps every head on DL;
   - the anchored head beats the unanchored decision head on DL (A16/A17, p < 0.001);
   - the stack beats Ettin alone (S1/S2);
   - the reranker teacher arm beats Laya (A11);
   - hurdle heads never leave their Platt start (T1 Δ = 0);
   - RLCD adds nothing;
   - 58k training queries add nothing over 12k;
   - no vote or learnt fusion beats the single best reranker for ranking;
   - query conditioning: null (§2).

**Disclosed problems:**
- The final-head switch to `attn_anchor_dec` was partly informed by DL results. It is also justified on validation.
- T1/T2, the pre-registered primaries, compare heads that never trained. They are reported as is, with the diagnostic.

---

## 5. New this week: API decision teachers (collection finished or nearly)

Two decision models via OpenRouter: `typesafe/jev-1.14` and `google/gemini-decision-1`.
- Each sees a query plus the student's top-32 passages.
- Each answers "any relevant?" and "how many relevant (0–9)?" as distributions.
- Settings: `data_collection=deny`; private outputs in `work/teachers/<model>/<split>.{jsonl,npz,json}`.
- Total spend: $19.80 of a $20 key limit (collection finished).

**Coverage.**
- Complete for both teachers: DL21, DL22, DL23, seldev, calib and the 12k qtrain.
- Exceptions:
  - 1 calib and 8 qtrain pools refused by Gemini's content filter;
  - the extra 46,201 qtrain58 queries (not in qtrain): Jev 46,189, Gemini 26,395 (stopped at the budget).
  - qtrain58 pools come from a different candidate set from qtrain's (only 33% passage overlap for the same query), so qtrain answers are kept with qtrain pools and not copied into qtrain58.
- **Nothing was collected on DL19/20.**

**Teacher quality on the splits they will train or select on.** The teacher's count is compared with the judged count in its window.

| Split | Jev count MAE | Gemini count MAE | Jev / Gemini mean expected count | Mean judged count |
|---|---|---|---|---|
| DL21 (select) | 1.99 | 2.27 | 7.65 / 6.29 | 12.7 |
| DL22 (train) | 1.72 | 2.03 | 5.75 / 3.95 | 6.49 |
| DL23 (train) | 2.34 | 2.14 | 5.92 / 4.16 | 5.56 |
| seldev (guard) | 3.30 | 2.32 | 4.14 / 3.12 | 0.87 |
| qtrain | 2.23 | 1.58 | 2.99 / 2.31 | 0.80 |

**Caveats we see:**
- The count scale stops at 9, so DL pools with more than 9 relevant passages are clipped. DL21 has a judged mean of 12.7 on the window.
- On MS MARCO the teachers' counts (2–4) far exceed the sparse judged count (about 0.8). This is likely because the teachers see unjudged relevant passages: the same label-density gap from the other side.

The Laya teachers and the reranker-teacher arm are cached for calib/seldev/qtrain.

---

## 6. Plan from 17 Dec to 21 Dec

### Compute available

| Resource | What's available |
|---|---|
| Mac | CPU only |
| NYU cluster CPU partition | Head jobs take about 1 h per backbone |
| Course A100 | About 12.6 h left, kept free |
| Kaggle | Up to 2 GPU sessions |
| Shadeform | $50 credit. Smoke test passed: A4000 at $0.15/h; A100 $1.36/h; H100 $2.70/h. Paid runs need the team's approval. |

Head training does not need a GPU, so no GPU job is planned.

### Steps

| # | When | Work | Output |
|---|---|---|---|
| 1 | 17 Dec | Done: API collection finished; per-split teacher npz files built (qtrain and qtrain58 kept separate). | `work/teachers/{jev,gemini}` |
| 2 | 17–18 Dec | **Main experiment** (`dense.py`) on Stack 1, Ettin-400m and Qwen3-4B, with the new teacher rows: `+jev`, `+gemini`, `+jev+gemini` mean, `+laya`, `+rerankers`. Selection on DL21; test DL19/20 against `offset`. | `work/dense/<backbone>/tables.md` |
| 3 | 18 Dec | **Teacher pretraining arm.** Pretrain the count branch on qtrain teacher counts (12k, plus 58k as a scale check), then fine-tune on DL22/23. Matched control: the same steps without the teacher. Kept only if DL21 selection prefers it. | Extra rows in step 2's tables |
| 4 | 18 Dec | Phase 3 leftovers already prepared: transfer `apply` (BEIR SciFact and TREC-COVID, FreshStack, BRIGHT), depth 20/50, dense/hybrid pools, shuffle invariance, stack 2. | `apply` outputs |
| 5 | 18 Dec (freeze) | Record the query-ablation null result, dense results and teacher results in `findings.md` and plan.md §5. | Docs |
| 6 | 19–20 Dec | Report and slides, built like the baseline deliverables in `baseline/deliver/`. | Report + deck |
| 7 | 20 Dec | Baseline branch: fetch the final Qwen runs, rebuild, commit, push. | `feature/baseline` |
| 8 | 21 Dec | Final checks and submission. | |

### Planned headline (if step 2 confirms it)

"A frozen reranker's decisions transfer once calibrated to the target's label density. Candidate attention and teachers are judged by how much per-query *count* they recover beyond one global offset."

---

## 7. Future work (report only, not run)

- Count supervision with a wider scale: an open-ended count question, or per-passage teacher judgments aggregated into a count. This would remove the 0–9 clip.
- A density-aware first stage: route by predicted count to a different depth.
- End-to-end fine-tuning of the backbone with the decision loss. This breaks rule 1, so it is listed only as future work.
- Using the dense-label offset as a domain-adaptation baseline for other collections (BEIR) with a handful of labelled queries.

---

## 8. Questions for the reviewer

1. **Teacher use (§5, §6 steps 2–3).** Is "teacher expected count as an auxiliary target on DL22/23" plus "pretrain on qtrain teacher counts, then fine-tune on DL22/23" the right way to use the API teachers within rule 2?
   - Given the 0–9 clip, should the target be the teacher's P(count ≥ k) for small k instead of its mean?
   - Should the MS MARCO teacher counts be rescaled to DL density, and if so how without touching DL19/20?
2. **Selection (§2).** DL21 has only 53 queries. Is selecting on DL21 count MAE with a Brier guard sound, or should we cross-fit across DL21/22/23 (three folds) and train the final model on all three?
3. **Statistics.** We test on pooled DL19+20 (97 queries), seed-averaged per query, with paired bootstrap and permutation p-values, and Holm on T1/T2 only.
   - Is that enough?
   - Should the new teacher rows get their own family-wise correction?
4. **Is the headline in §6 defensible?** Or should the report lead with something else? Name the 3–4 results that should lead the slides.
5. **Anything missing for the proposal's coverage?** Compare against proposal.md.
6. **Cuts.** If time runs short by 18 Dec, which of steps 2–4 should be cut first?
7. **Shadeform.** Is there any GPU experiment worth up to about $20 that would materially strengthen the report? Our default is none.

---

## 9. Reply format (please write `reply.md`)

```markdown
# Review of ask.md
## Verdict (3–5 lines)
## Answers to §8 (numbered 1–7, each: recommendation, reason, concrete change)
## Problems we did not list (severity: high / medium / low)
## Suggested changes to §6 plan (table: step, change, cost in hours, expected effect)
## Report framing (the 3–4 lead results, in order)
```

Please keep within the fixed rules in §1. Mark anything that is a guess as such. Cite file and line where you refer to code.
