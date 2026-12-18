# Review request, round 2: what should we train on a GPU now? (17 Dec 2026)

*LayaRanker-Q, NYU CS 6913 Project 16. Round 1 is archived as [ask_v1.md](ask_v1.md) and [reply_v1.md](reply_v1.md); read those for the project, the architecture and the results so far.*

**To the reviewer.** Please write your answer to **`reply.md`** in the format in §6.

Round 1 concluded that no GPU was needed for the *evaluation* fixes, and we agree; those fixes are now in `src/rerank/q/dense.py` (v2). This round asks a different question: **with the teacher data we now hold, is there a GPU training or distillation experiment worth running before the 18 Dec freeze?** If not, say so; "no" is an acceptable answer.

---

## 1. What changed since round 1

**Evaluation fixes applied in `dense.py` v2, CPU-only, not yet run on full caches:**
- tie rule = report rule (`decide.ranking`);
- seldev guard = weak-label Brier over all rows;
- exact expected-F1 cutoff;
- `shift3` baseline: one global shift fitted with the heads' three losses;
- a strict-improvement promotion rule;
- seed-averaged per-query testing, with the ensemble as separate `-ens` rows;
- per-seed metrics saved;
- teacher mixtures loaded correctly (`jev+gemini`, windows checked identical);
- the teacher loss is now the 9-threshold P(count ≥ k) match, with the capped mean kept as the `~mean` ablation.

**Teacher data collected and final.** Total cost: $19.80 of OpenRouter credit.

| Split | Jev | Gemini | Use |
|---|---|---|---|
| DL21 / DL22 / DL23 | 53 / 76 / 82 | same | select / train / train |
| seldev, calib | 1,000 each | 1,000 / 999 | guard, calibration |
| qtrain (12k MS MARCO train queries) | 12,000 | 11,992 | pretraining |
| qtrain58 extras (different candidate pools from qtrain) | 46,189 | 26,395 | scale check |
| DL19 / DL20 | none | none | held-out test |

- Each record is a distribution over 0–9 relevant passages ("9" means 9 or more) plus P(any), for the Ettin-400m top-32 window.
- Teachers saw the passage text: query plus 32 passages, each truncated at 1,200 characters.

**Compute.** The cluster is no longer used. The cached reranker vectors (Ettin-400m, Qwen3-4B and BGE-M3 on the 12k training queries and every eval split; 7.6 GB) are being copied to the Mac.

| Resource | Available |
|---|---|
| Mac | 10 CPU cores, 16 GB RAM, no GPU use allowed |
| Shadeform | $50 credit, hourly rental, any GPU. Smoke-tested: A6000 48 GB $0.50/h, A100 40 GB $1.36/h, H100 80 GB $2.70/h. |
| Kaggle | 2 × T4 sessions, about 30 h a week |
| Modal | No account yet |

**Time.** Freeze 18 Dec; report and slides 19–20 Dec; submission 21 Dec night. A GPU experiment must finish within about 24 h of wall clock, including our CPU-side evaluation.

**Fixed rules, unchanged.**
1. The rerankers stay frozen backbones; the ranking comes from the reranker's raw score.
2. Teachers teach decision behaviour only (answer or abstain, how many, where to cut), never per-passage relevance.
3. Nothing trains on or selects with DL19/20.
4. Every addition is kept only if validation (DL21, with the guards) improves.
5. No MS MARCO text is published. Rented machines are private, so data may go there.

### Where the Jev and Gemini answers are used

In every use the teachers supply only decision behaviour (how many are relevant, whether any are), never per-passage relevance. The ranking never changes.

| # | Use | Data | How | Claim it supports |
|---|---|---|---|---|
| U1 | **Auxiliary target in the main experiment** (`dense.py`) | DL22/23 (train), DL21 (select) | Rows `att-512x3+jev`, `+gemini`, `+jev+gemini` add one loss: the head's P(count ≥ k) on the teacher's 32-passage window matches the teacher's, for k = 1..9. `~mean` = capped-mean ablation. Each row is compared with the identical head without the teacher; promoted only if DL21 count MAE is strictly lower; tested on DL19/20 with a separate Holm family (3 contrasts). | "Teacher count behaviour improves the head's count / cutoff beyond human labels alone" |
| U2 | **Pretraining** | qtrain 12k; qtrain58 extras 46k as a scale check | Pretrain the head's count branch on teacher distributions (MS MARCO labels can't teach count: about 1 positive per query), then the identical DL22/23 fine-tune. Matched control: labels-only pretraining on the same pools, steps and seeds; plus the dense-only start. | "Teacher pretraining helps; more teacher data does / doesn't help" |
| U3 | **Distillation into a local model** (G1 below, pending this review) | qtrain + qtrain58 | A small long-context model reproduces the teachers' count distribution from the query + 32 passages. It is the only way to bring the teacher signal to DL19/20, which the APIs never saw. | "A frontier decision API can be compressed into a local count model" |
| U4 | **Stand-alone report evidence** | DL21–23, seldev, calib | How well frontier decision models count relevant passages. DL21: Jev count MAE 1.99, Gemini 2.27, constant 3.28; their mixture is best on 9-threshold Brier (0.167 vs 0.215). On MS MARCO they see 2–4 relevant passages where judgments mark about 0.8: the label-density gap from the other side. | Analysis section; motivates U1–U3 |

calib and seldev answers are used only for diagnostics (teacher calibration, threshold Brier, agreement), never for training. DL19/20 were never sent to the APIs.

---

## 2. Candidate GPU experiments

These are our ideas, with rough cost estimates (not measured). Rank them, change them or reject them.

### G1. A distilled "count model": an offline student of the API teachers

**The idea.** Train a small cross-encoder that reads the *text* of the query plus its top-32 passages, which is exactly what the API teachers saw, and outputs the same 10-way count distribution and P(any).
- **Architecture:** a long-context encoder (ModernBERT-base or Ettin-150m/400m with 8k context, roughly 32 × 250 tokens), mean or [CLS] pooled, with a 10-way head.
- **Training data:** distil on qtrain + qtrain58 (Jev: about 58k pools; Gemini: about 38k pools). Loss: KL to the teacher distribution, or to the Jev/Gemini mixture where both exist.
- **Why it matters:** the API teachers never saw DL19/20, so at test time a decision model can only use a teacher signal if a local model reproduces it. This makes "the teacher's count" a *feature available at test time*, not only a training target. It is also a proper distillation result for the report: a frontier decision API compressed into a local model.
- **Cost:** about 58k pools × 8k tokens. Our guess is 2–4 h on one A100 or H100 for 1–2 epochs, $5–15 on Shadeform.
- **Open question:** does rule 2 allow a learned count *feature* at test time? It is decision behaviour (how many are relevant), not per-passage relevance, and the ranking is untouched.

### G2. The same student on vectors instead of text (no GPU)

A candidate-attention head on the cached pair vectors, trained to predict the teacher distribution on qtrain/qtrain58. This is round 1's "teacher pretraining" arm. It is CPU-only and already planned; it is listed here as the baseline G1 must beat.

### G3. Laya teacher on DL21–23 (GPU scoring only)

Laya's answers exist only on calib, seldev and qtrain. Scoring DL21–23 (about 211 pools × 100 pairs) would let the Laya row run in the dense experiment on equal terms with Jev and Gemini. Cost: under 30 min on an A6000, under $1.

### G4. Regenerate the missing backbone caches

Other 5 backbones on the 12k queries; 58k caches for Stack 1. This is only useful if the scale check or the single-backbone rows matter for the report. Cost: 1–3 h, $2–8.

### G5. A LoRA-tuned decision variant of the backbone (breaks rule 1, so report-only)

Fine-tune Ettin-400m end to end with the decision losses and teacher counts. It would be an upper-bound row: "what if the backbone were allowed to move". It is expensive to do properly (hours, several seeds) and outside the proposal's design. We lean towards skipping it.

---

## 3. What we need to know about distillation specifically

1. **Target.**
   - What should G1 distil: Jev, Gemini, their mixture, or a product of experts?
   - Should the 9+ bin be treated as censored, and how?
   - Should the student also predict P(any) separately, or derive it from P(count ≥ 1)?
2. **Domain shift.**
   - On MS MARCO the teachers predict about 2–4 relevant passages where judgments mark about 0.8. On DL22/23 the teachers *under*-count (mean 4–6 against 5.6–6.5 judged, many pools clipped at 9).
   - Should the student be fine-tuned on DL22/23 human counts after distillation, as we plan for the heads? Should DL21 select between "distilled only" and "distilled + DL fine-tuned"?
3. **How the student is used.** Which is cleanest?
   - (a) As an extra pool-level input feature to the decision head.
   - (b) As a prior on the count branch.
   - (c) As a stand-alone decision baseline: its count drives the cutoff directly, with probabilities from `shift3`.
4. **Controls.** What is the minimal matched control so that "distillation helped" is a defensible claim? Candidates:
   - the same student trained on human labels only;
   - the same student with shuffled teacher targets;
   - G2 at equal data.
5. **Seeds and statistics.** With one GPU day, how many seeds per arm, and which comparisons go into a Holm family?
6. **Data leakage.** qtrain/qtrain58 are MS MARCO *train* queries. Ettin was pretrained on MS MARCO train. Does that bias a distilled student in a way the report must disclose?

---

## 4. Our current default

If the reviewer sees nothing better:
- run **G3** (cheap, makes the Laya row fair);
- run **G1** as the single GPU experiment: Ettin-150m long-context student, Jev+Gemini mixture target, 1 epoch on about 38k pools where both teachers answered, then a DL22/23 fine-tune variant, 3 seeds, selected on DL21;
- run **G2** on CPU as its control;
- skip G4 and G5.

Total about $15–25 of Shadeform credit.

---

## 5. Questions

1. Is G1 worth running at all within the freeze, and does it respect rule 2 when used at test time? If not, what is?
2. Rank G1–G5 (and any you would add) by value to the report per GPU hour.
3. Answer §3's six distillation questions.
4. For the chosen GPU run(s), give a concrete recipe:
   - model and context length;
   - input format;
   - loss;
   - learning rate, batch size and epochs;
   - number of seeds;
   - expected GPU hours on an A100 or H100.
5. What should we pre-check on CPU before paying for any GPU time? For example token lengths, teacher agreement, a tiny overfit test.
6. What would make you stop the GPU run halfway, and what do we report if it fails?

---

## 6. Reply format (`reply.md`)

```markdown
# Review of ask.md (round 2)
## Verdict (3–5 lines: run / don't run, which)
## Ranking of G1–G5 (+ yours): table with value, cost in GPU h and $, risk
## Distillation answers (§3, numbered 1–6)
## Recipe for each run you recommend (§5.4)
## CPU pre-checks and stop rules (§5.5–5.6)
## Problems we did not see
```

Please keep within the fixed rules in §1. Mark guesses as guesses, and cite file and line where you refer to code.
