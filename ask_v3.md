# Review request, round 3: a larger experiment grid and heavy heads (18 Dec 2026)

*LayaRanker-Q, NYU CS 6913 Project 16. Earlier rounds: [ask_v1.md](ask_v1.md) / [reply_v1.md](reply_v1.md) (evaluation fixes), [ask_v2.md](ask_v2.md) / [reply_v2.md](reply_v2.md) (GPU and distillation). Please write your answer to **`reply.md`** in the format in §5.*

---

## 1. Where we are

**Code.** Everything from rounds 1–2 is implemented, CPU-checked on small inputs only, and not yet run on the full caches.
- **`src/rerank/q/dense.py` v2:**
  - report tie rule; weak-label seldev guard; exact expected-F1 cutoff;
  - `shift3` baseline;
  - exact answerability loss (no clamp);
  - capped `~mean` ablation;
  - selection fallback; per-seed abstention;
  - seed-averaged testing plus `-ens` rows;
  - correct teacher mixtures with the 9-threshold loss.
- **`src/rerank/q/student.py`:**
  - count students G0 (scores only, 4,810 parameters) and G2 (one 64-wide attention block on frozen vectors);
  - arms: teacher mixture, labels-only, shuffled teacher;
  - used as a count prior with one fitted weight, where weight 0 gives the reference;
  - the calib-overlap query is excluded.

**Data.** Cached vectors for Ettin-400m, Qwen3-4B and BGE-M3 are arriving from the cluster (75 of 81 parts), covering:
- the 12k training queries;
- DL19–23, seldev, calib and dev.

The 58k caches were *not* transferred, being tens of GB. API teacher answers are complete (see ask_v2 §1).

**Time.** It is 18 Dec. Freeze tonight, report and slides 19–20 Dec, submission 21 Dec night. Roughly 12 hours remain for experiments.

**Compute.**
- Mac: 10 CPU cores, 16 GB RAM.
- Shadeform: $50 credit; A6000 $0.50/h, A100 $1.36/h, H100 $2.70/h.

**Fixed rules, unchanged.**
1. The rerankers are frozen; the ranking comes from the raw score.
2. Teachers teach decision behaviour only.
3. Nothing trains on or selects with DL19/20.
4. Keep only what improves validation (DL21 with the guards).
5. No MS MARCO text is published.

---

## 2. The team's request

The team wants to **"do a lot of potential experiments, heavy head training on all data, and boost accuracy"**. Here "accuracy" means the decision outputs (count MAE, cutoff F1, abstention), because the ranking cannot change. Our proposed grid:

| # | Experiment | Training data | Compute |
|---|---|---|---|
| E1 | Head size sweep: attention 256×2, 512×2, 512×3, **768×4, 1024×4**, plus a parameter-matched pooled FFN | DL22/23 (158 queries) | Mac |
| E2 | **Heavy head (1024×4) pretrained on all teacher data**, then fine-tuned on DL22/23. Arms: teacher-target pretraining, labels-only pretraining, no pretraining. | qtrain 12k + 46k extras | Shadeform GPU (~$5–10, including rebuilding the 58k caches) |
| E3 | Learning rate × steps sweep: {3e-5, 1e-4, 3e-4} × up to 2,000 steps, on the best E1 size | DL22/23 | Mac |
| E4 | Count students G0, G2, a larger G2 (256×2), and G0+G2 combined as the prior | 12k (+46k) | Mac |
| E5 | Best head **plus** the student prior together | both | Mac |
| E6 | Round 1's cutoff head (11 length biases) and a two-parameter scale + shift on the winner | DL22/23 | Mac |
| E7 | Ensembles: 5 seeds; across backbones (Stack 1, Stack 2, Ettin-400m, Qwen3-4B) | — | Mac |

---

## 3. Our doubts

1. **Selection overfitting.**
   - DL21 has 53 queries, and the grid has about 40–60 rows once arms × sizes × learning rates are counted. Picking the best of 50 rows on 53 queries will overfit the selection: the winner's DL21 advantage will shrink on DL19/20.
   - Is a pre-registered grid with "report every row" enough?
   - Or should we select hierarchically (size first, then learning rate, then add-ons), or cross-fit selection over DL21/22/23 folds?
   - How should a winner's test result be presented so it isn't a garden-of-forking-paths result?
2. **Heavy heads on 158 queries.**
   - Phase 2's larger head (`xl`, 512×2) did not beat the small one, and the anchored 64-wide head won.
   - Round 2's pilot found that tripling the student's training data changed nothing.
   - Is a 1024×4 head (~25M+ parameters) trained on 158 dense-label queries plausible at all, or should "heavy" only be tried *with* pretraining (E2)?
3. **E2's domain gap.**
   - Pretraining on MS MARCO pools (sampled distractors plus retained positives, about 0.8 judged positives) and then fine-tuning on natural DL pools: does the pretraining carry anything useful across?
   - Or does fine-tuning on 158 queries erase it?
   - What is the minimal design that can show a pretraining benefit: frozen body + new head, LP-FT, or full fine-tuning with a small learning rate?
4. **Is E2 worth the GPU?** The 58k caches must be regenerated (about 1 h GPU) before E2 can use the extras. Round 2 found no scale benefit for the student at 12k vs 38k. Should E2 use 12k only, which needs no GPU, just CPU time? The Mac can do it in about 1–2 h per seed at 1024×4.
5. **Which "accuracy" leads?** Count MAE was the selection metric. Should the report's headline accuracy be F1 at the expected-F1 cutoff, count MAE, or both? Can a row be promoted on MAE if its F1 drops?
6. **Ensembles (E7).** Averaging across backbones mixes different raw scores, while the ranking stays Ettin's for the stacks. Is a cross-backbone probability ensemble legitimate under rule 1, or only seed ensembles per backbone?
7. **Cutting.** If only half the grid finishes, which rows must exist for a coherent report?
8. **Anything in the grid that cannot improve the metric by construction**, so we should drop it now?

---

## 4. Our default if the reply says nothing

- **Pre-register a hierarchical grid**:
  1. E1 sizes at a fixed learning rate;
  2. E3 learning rate on the winning size;
  3. E4 students;
  4. E5 combination;
  5. E6 add-ons.

  Each stage is promoted only on strictly lower DL21 MAE than the previous stage's winner, with guards.
- **Run E2 on 12k only, on CPU**: 1024×4, the three arms, 3 seeds. No GPU unless the reply recommends it.
- **E7:** seed ensembles only, plus Stack 1 vs Stack 2.
- **Report:** every row in an appendix. The main table shows `shift3` → best E1 → +E4/E5 → final, with DL19/20 opened once at the freeze.

---

## 5. Reply format (`reply.md`)

```markdown
# Review of ask.md (round 3)
## Verdict (3–5 lines)
## Answers to §3 doubts (numbered 1–8)
## The grid you would pre-register (table: stage, rows, selection rule, compute, keep/cut)
## GPU: yes/no, which run, budget
## Report: which rows form the main table
## Problems we did not see
```

Please stay within §1's rules. Mark guesses as guesses, and cite file and line for code.
