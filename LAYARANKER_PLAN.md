# LayaRanker: full plan and current state

*As of 26 Nov 2026, after the external audit (`findings.md` §22). This file is a self-contained briefing. The detailed record, with every measurement and every decision, is `findings.md` in the repo root, especially §18–22. Where this file and `findings.md` disagree, `findings.md` wins.*

---

## 1. Project

*The course's Project 16 description, and how each part of it is answered, is in `PROJECT16.md`.*

- **Course:** NYU CS 6913 (Web Search Engines), Project 16, comparing cross-encoders and bi-encoders for ranking.
- **Team:** Mitran (GitHub `mitran27`) and Sanchusri (Kaggle `sanchukb`). Sanchusri leads retrieval and evaluation.
- **Deadlines:**
  - experiments freeze **13 Dec 2026**;
  - report and slides 14–17 Dec;
  - our own final deadline **18 Dec**;
  - hard course deadline 20 Dec.
- **Two deliverables:**
  1. **`baseline/`**, the full Project 16 study on its own: 9 pretrained bi- and cross-encoders, our own fine-tuned encoders, and MS MARCO → BEIR / BRIGHT / FreshStack / NevIR transfer. Its `RESULTS.md` §10 is the bar LayaRanker must beat. It must stand as a complete submission even if LayaRanker fails.
  2. **LayaRanker**, our own reranker (this document). Run tags start with `lr-`.

### What the proposal commits us to

- The core model is a pair encoder plus **an additional self-attention module over the candidate vectors**.
- Calibration is reported with the **Brier score and reliability plots**; ECE is secondary.
- Metrics: MAP, MRR@10, nDCG@10/100, Recall@100, latency, GPU memory.
- **The labels-only model is the main result.** Distillation, packed stage 2, [INT] tokens, the hybrid first stage, RLCD, the seed ensemble and extra benchmarks are reported as extensions or ablations.

---

## 2. Standing rules from Mitran (all in force)

1. **Never use the Mac GPU (MPS).** Local work is CPU only. GPU work goes to NYU Torch A100s or Kaggle.
2. **No test files.** Check changes with quick one-off runs; don't write or keep test cases.
3. **Nothing is optional.** Anything that might improve accuracy or speed must be tested, and it is kept only if validation improves.
4. **Compress nothing.**
   - No lossy or compressed shortcuts: no quantized teacher, no reduced data.
   - Transport files go as plain parts (`split -b 90m`), or as `zip -0` / plain `tar`.
5. **Keep each comparison in its own folder** (baseline study).
6. **Kaggle is for basic trainings.**
7. **No A100 or Kaggle files on GitHub main.** `experiments/` is git-ignored in the main repo.
8. **Don't commit to the main repo** unless asked.
9. **Data licensing:**
   - MS MARCO is non-commercial. Never publish MS MARCO or course text publicly.
   - Kaggle datasets must be private.
   - The public repo `mitran27/wsfinal-hpc` holds **ids only**.
10. **Kaggle token:** it is in repo-root `kaggletoken`, which is git-ignored.
    - Pass it only as `export KAGGLE_API_TOKEN=$(cat kaggletoken)`.
    - Never print it, and never write it into notebooks or logs.
11. **Pronouns:** use they/them for team members.

---

## 3. Architecture (inference)

```
Query q + BM25 top 100 (course 1M corpus)           [hybrid BM25+dense first stage: gated, Sprint 5]
  │
  ▼  STAGE 1, CORE MODEL, ALL 100 PASSAGES
Pair encoder: Laya (ModernBERT-large, convaiinnovations/laya @ 1c5edc17…)
  · input "q [SEP] p_i", ≤ 256 tokens (≤ 64 for the query); passage median 70, p99 176, max 327 tokens
  · LoRA r16 (α 32, dropout 0.05), or full fine-tuning (Sprint 2 decides)
  · [INT] tokens attending across passages inside the encoder layers: gated, Sprint 3
  │  pooled vectors [N, 1024]
  ▼
Projection 1024 → 256   (+ BM25 score as a per-passage feature: gated, Sprint 3)
  ▼
Candidate attention block: N passages + a learned [SET] token attend to each other
  · NO position embeddings, so reordering the pool changes no score
  · 4 heads, width 256, FFN 1024, padding masked; 1 block (2 blocks gated, Sprint 3)
  ▼
├─ Shared ordinal decision head: score s_i, thresholds θ1 < θ2 < θ3, P(g_i ≥ k) = σ(s_i − θ_k)
└─ Set head on [SET]: P(any passage in the list is relevant)
  ▼
[Packed Laya stage 2 over the top 20: CUT by the audit (ModernBERT local attention); one fixed
 screen with the query repeated per passage only if the buffer allows after R4]
  ▼
Calibration: Platt (a, b) and thresholds θ, fitted on the calib split, matched to the TREC base rate
  ▼
Decision layer: order by expected grade; result count m per query maximises expected F1;
                abstain when P(any) is low or m = 0  →  typed `rank` decision
```

**Trainable size (LoRA):** 7.2M LoRA parameters + 1.05M head parameters.

**Variants that share the code path**, chosen with `rerank finetune <variant>`:
- `pointwise`: no cross-candidate attention;
- `candidate`: attention, no [SET]/ordinal;
- `ffn_control`: same parameter count, no attention;
- core = `candidate` + `model.set_token=true model.ordinal=true`;
- plain ModernBERT-large: `backbone.kind=hf backbone.fallback=answerdotai/ModernBERT-large`.

**Is it a decision model without RLCD?** Yes.
- It outputs typed, calibrated probabilities and trains on proper scoring rules (CE + BCE + ordinal BCE), like Clef's CE + Brier.
- RLCD is Laya's own main training method; Clef uses it as a secondary target.
- RLCD is not required by the proposal, so it gets one gated run.

---

## 4. Training

### Data and splits

- **Validation, calibration and every reported number** use the **course 1M-passage corpus**:
  - `val` (1,000 queries, model selection only) and `calib` (1,000 queries) are drawn from MS MARCO training queries;
  - `dev` (1,000 course queries), DL19 (43) and DL20 (54) are reported, **never used for selection**.
- **Training uses the full 8.8M MS MARCO collection (`train500`):**
  - 502,939 judged training queries, minus 16 held-out text overlaps, minus the 2,000 val/calib → **500,923**;
  - exact BM25 (k1 1.2, b 0.75, same tokenizer) top 100 over 8,841,823 passages;
  - **308,826 (61.7%) have their judged positive in the top 100** and can train today. Inserted positives (to build) would add the rest.
- **Files:**
  - `work/candidates/train500.tsv`, 1.54 GB (`qid pid rank bm25 grade`; grade −1 = unjudged);
  - `work/index_full/`;
  - `work/splits/train500.qids`;
  - built by `rerank fullpool` (`src/rerank/data/fullpool.py`, an exact fast BM25 with precomputed impacts and a rare-term proof).
- **Earlier training sets, for reference:**
  - Phase 1 `train`: 20k queries, 15,761 trainable;
  - stage 3 `train58`: 58,201 queries over the course corpus, 46,074 trainable.

### Step and losses

- Each step reads **8 queries**, each a group of **16 passages**: the judged positive plus BM25 negatives from ranks 1–100. Inference scores all 100.
- **Losses:**
  - listwise softmax CE;
  - 0.5 × per-passage BCE on the head's relevance probability;
  - 0.5 × set-head BCE, trained with constructed empty pools.
- **Empty pools:**
  - Today, 15% of groups have their positives dropped. That *replaces* ranking groups, so the core model gets about 15% less ranking signal than pointwise.
  - Fix, Nov 26–28: *add* empty pools to the batch instead.
- **Optimiser:**
  - AdamW: LoRA lr 2e-4, head lr 1e-3, weight decay 0.01;
  - linear warmup, then linear decay to 0;
  - gradient clipping at 1.0;
  - bf16 on the A100.
- **Screens:** 8,000 steps with validation every 1,000 on 500 val queries. Checkpoint = best val MRR@10.
- **Speed:** about 1.17 s per step on an A100-40GB (LoRA, 256 tokens).
  - 8,000 steps take about 2.6 A100 h including evaluation.
  - A full pass over 308,826 queries is about 38,600 steps, **≈ 12.5 h with LoRA**.
  - Full fine-tuning is assumed to cost 2× LoRA, so ≈ 25–30 h; **not measured yet**.

### Training signals to add (each gated)

| Signal | Loss | Sprint |
|---|---|---|
| Inserted positives (the 38% of queries whose positive BM25 missed) | positive inserted into the group | 2 |
| Dense hard negatives (bi-encoder over 8.8M) | mixed into groups | 1–2 |
| Teacher: CE ensemble (bge-reranker-large + gte-reranker-modernbert + MiniLM-L12) over the training pools (all 100, or a 32-passage subset if throughput requires); no LLM teacher | listwise KL + MarginMSE | 1–2 |
| RLCD | Gaussian logit noise, proper-score reward, REINFORCE with a group-mean baseline; kept only under the calibration/decision gate | 5 (one run) |

---

## 5. Results so far

### Phase 1: 20k queries, 3,000 steps

10.6 A100 h used.

| Run | Val MRR@10 | Dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 |
|---|---|---|---|---|
| BM25 | — | 0.398 | 0.452 | 0.491 |
| Pointwise (mean of 3 seeds) | 0.539 | 0.606 | 0.732 | 0.707 |
| Core (mean of 3 seeds) | 0.540 | 0.606 | 0.732 | 0.705 |
| Best baseline (bar) | — | 0.636 (bge-reranker-base) | 0.746 (MiniLM-L12-CE) | 0.750 (bge-reranker-base) |

At 20k queries, candidate attention added nothing. Validation stopped rising at step ≈ 1,500, inside the first pass.

### Stage 3: 58k queries, 8,000 steps

11.6 A100 h used.

| Run | Val MRR@10 | Dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 |
|---|---|---|---|---|
| **Core 58k s13 / s14** | **0.557 / 0.551** | **0.624 / 0.617** | **0.734 / 0.740** | **0.725 / 0.712** |
| Pointwise 58k s13 | 0.545 | 0.609 | 0.716 | 0.694 |
| Core, plain ModernBERT-large, 58k | 0.564 | 0.619 | 0.735 | 0.727 |
| Core, LoRA r64, 20k | 0.527 | 0.610 | 0.715 | 0.719 |

- **Candidate attention now helps.** Both seeds beat pointwise on val. On dev, the paired bootstrap 95% CI for s13 vs pointwise is [+0.004, +0.025] MRR@10.
- **More data helps the listwise model only:** from 20k to 58k, core dev +0.014, pointwise +0.003.
- **Core's val curve is still rising at step 8,000**; pointwise peaks at step 3,000.
- **Laya vs plain ModernBERT-large:** no measurable advantage either way (1 seed each).
- **LoRA r64 is worse:** closed.
- **The gap to the bar on dev** is now ≈ 0.012–0.019.

### Stage 4 / Sprint 0: 500k queries (running, 26 Nov)

| Tag | What it runs | Hours | State |
|---|---|---|---|
| `lr-core-500k-s13` | core, 8,000 steps | 3.5 | running |
| `lr-pointwise-500k-s13` | pointwise, 8,000 steps | 3.5 | being resubmitted |
| `lr-core-500k-16k-s13` | core, 16,000 steps | 6.5 | being resubmitted |

The two resubmitted jobs first failed because several jobs unpacked the shared collection at once ("Stale file handle"). That is fixed: temporary files are now per job, and the run's exit code now reaches Slurm.

### Budget

- **520 A100-40GB h in total.** About **22 h spent** (Phase 1 + stage 3), so about **498 h remain**.

---

## 6. The plan (plan of record = `findings.md` §22, the merged plan after the 26 Nov audit)

Every sprint ends with a working, evaluated LayaRanker (releases R0–R5). Screens run 8,000 steps on `train500`; only the finals take long runs.

| Sprint | Dates | Work | A100 h | Release |
|---|---|---|---|---|
| 0 · Scale | Nov 26–28 | Core and pointwise at 500k (8k steps), core at 16k steps; OOD probe #1; CPU Brier/reliability check of stage 3 | 13.5 | R0 Nov 28 |
| 1 · Labels | Nov 28–Dec 1 | Teacher throughput test, then the CE ensemble (bge-reranker-large + gte-reranker-modernbert + MiniLM-L12) over the training pools (all 100 per query if it fits ≈ 12 h, else a 32-passage subset); dense negatives with Part 1's best bi-encoder over 8.8M (3) | 15 | R1 Dec 1 |
| 2 · Recipe | Dec 1–3 | × 2 seeds: distillation + dense negatives + leakage-safe inserted positives vs R0; LoRA vs full fine-tuning (measure the real cost); full-FT learning rate; OOD probe #2 | 31 | R2 Dec 3 |
| 3 · Architecture | Dec 3–5 | × 2 seeds on R2: [INT] tokens, 2 blocks, BM25 feature (leak-safe), mixed group sizes 16–64; OOD probe #3 | 44 | R3 Dec 5 |
| 4 · Finals | Dec 5–9 | 40k steps with full FT (62.6k if LoRA wins): LayaRanker × 3 (90), labels-only × 2 (60, the proposal's main result), pointwise × 2 (60), plain ModernBERT-large × 1 (30), leave-one-out per kept part (25); OOD probe #4 | 265 | R4 Dec 9 |
| 5 · Bridge + RLCD | Dec 8–11 | Hybrid first stage: best Part-1 bi-encoder fused with BM25 (3); RLCD under the calibration gate (8); seed ensemble | 11 | R5 Dec 11 |
| 6 · Evaluation | Dec 10–13 | Dev, DL19/20, BEIR, BRIGHT, FreshStack, NevIR; latency and peak memory; Brier, ECE, reliability, decision F1, risk–coverage | 25 | freeze Dec 13 |
| **Total** | | | **404.5** (+ ≈ 93.5 buffer of ≈ 498 left) | |

- **Cut by the audit:**
  - **packed stage 2**, because ModernBERT's 128-token local attention hides the query from most packed passages;
  - **the 8B LLM teacher**, because it is too slow unquantized.
- **Buffer use, in order:** reruns and preemptions first; then one 10 h screen of a fixed packed stage 2 (the query repeated before each passage), if the buffer is intact after R4.
- **Cut order if short:** third final seed (−30 h), then the second leave-one-out seed (−12 h).
- **OOD probes** (SciFact, FiQA, ArguAna, NevIR; about 15 min) run after R0, R2, R3 and R4. They are diagnostic only, never used for selection.
- **Wall-clock for the finals:** 3 A100s at once ≈ 4 days; 4 ≈ 3 days; the floor is one run (≈ 26 h with full fine-tuning at 40k steps).
- **Needs 3–4 concurrent A100 jobs.** Still to confirm: the concurrent job limit and the partition's maximum time. Checkpoint/resume is built before Sprint 2 either way.

### Selection rules (the promotion gate)

- **Selection uses the 1,000 val queries only.** Never select on dev, DL19 or DL20.
- **Promote a change only if all three hold:**
  - mean MRR@10 gain ≥ **+0.005** over the current best;
  - **both seeds** improve;
  - the paired-bootstrap 95% lower bound is **> 0**, resampling **qids** and averaging the 2 seeds per qid inside each draw.
- **Calibration/decision gate (RLCD):** Brier or decision F1 improves (qid-clustered CI > 0) and MRR@10 does not get worse.
- **Exception:** a change that costs nothing at inference and is needed for a proposal claim ([SET], graded head) is kept at a gain ≥ 0.
- **One change per screen.** Kept parts are re-checked together by leave-one-out at the end.
- **Kill rule:** a direction closes after **2 null screens**. Record its numbers in `findings.md` so it is never rerun.
- **Never leave a GPU idle.** Queue the next screens before the current ones finish.

### Avoid / dropped

| Avoid | Why |
|---|---|
| Selecting on dev/DL19/DL20 | They are the reported sets |
| Decisions from 1 seed on gains < 0.01 | Seed spread is 0.005–0.016 on dev |
| Loss tweaks beyond the planned set; post-processing as the main lever | Noise after 2–3 variants; gains come from data, labels, new signals |
| 512 tokens | Only 0.04% of passages exceed 236 tokens |
| 27B LLM teacher over all queries, UMBRELA grades, synthetic queries | 150+ h; the CE ensemble covers all 308k queries in ≈ 12 h |
| Quantized teacher | Compress nothing |
| 4B decoder stage 2; RL over the whole cascade | ≈ 10× inference cost; packing hurts small models |
| Packed Laya stage 2 (as designed) | ModernBERT's 128-token local attention hides the query from most packed passages (audit, §22) |
| 8B LLM teacher | Unquantized, ≈ 100–300 pairs/s: days over the pools |
| LoRA rank 64 | Measured worse (stage 3) |
| Full passes before the recipe is fixed | 12–30 h each |

---

## 7. Code work (CPU, local), ahead of each sprint

**Nov 26–28 (before Sprint 1):**
1. **Selection gate:** validation on all 1,000 val queries, plus the qid-clustered 2-seed bootstrap gate as a command.
2. **Calibration check:** a CPU Brier/reliability comparison of stage 3, Laya vs ModernBERT-large.
3. **Inserted positives** for queries whose positive BM25 missed, with their exact BM25 score (leak-safe).
4. **Empty pools** *added* to the batch, not substituted. Once teacher scores exist, a pool counts as empty only if its max teacher score is low.
5. **Teacher scoring:** a throughput test, then the CE-ensemble scoring job over the pools (A100). It can score all 100 passages or a 32-passage subset.
6. **Distillation loss:** listwise KL + MarginMSE.
7. **Dense negatives:** an index over 8.8M with Part 1's best bi-encoder, plus a mining job.
8. **Full fine-tuning:** backbone unfrozen, with its own learning rate. Measure its real cost per step.
9. **Checkpoint/resume:** unconditional.

**Nov 29–Dec 2:**
- [INT] tokens;
- normalized BM25 feature (leak-safe with inserted positives);
- mixed group sizes (2 blocks is already a config switch: `model.blocks=2`);
- ordinal-threshold anchoring (teacher-score quantiles, checked against DL21 grade shares; never DL19/20).

**Dec 2–6:**
- hybrid first stage (best Part-1 bi-encoder + BM25 fusion);
- RLCD inside fine-tuning (port the frozen-head RL objective);
- seed ensemble;
- OOD probe job.

Every new flag must reproduce the previous run exactly when it is off. Smoke-test on CPU with real weights for 2 steps, or on the A100 with the `lr-smoke` row, before any full job.

---

## 8. Compute workflow

### NYU Torch (A100-40GB): the "mailbox" repo

- **Account and partition:** `cs_gy_6643-2026fa`, partition `c12m85-a100-1`, one A100 per job, 12 CPUs, 48 GB RAM.
- **Mailbox repo:** `mitran27/wsfinal-hpc` (public, **ids only**).
  - Cloned locally at `experiments/A100/` (git-ignored in main).
  - Cloned on Torch at `/scratch/$USER/wsfinal-hpc`.
  - Work area on Torch: `/scratch/$USER/wsfinal/` (data, work, venv, logs, `out/<tag>/`).
- **Runs** are rows of `experiments/A100/runs.tsv`: `stage | tag | variant | seed | hours | --set overrides | eval splits`.
  - `# BUDGET_HOURS=520`.
  - `# A100_SETS=...` holds the defaults applied to every run.
- **Mac → Torch:** `bash experiments/A100/push.sh "msg"` copies `src/rerank` and `configs/pilot.toml` into the mailbox and pushes. Large id files go as plain 90 MB parts in `ids/`, joined by `jobs/run_job.sh`.
- **On Torch** (Mitran runs this): `cd /scratch/$USER/wsfinal-hpc && git pull && bash jobs/submit.sh <stage>`.
  - It skips done or queued runs and enforces the budget.
  - Jobs `git pull` when they start.
  - Logs: `/scratch/$USER/wsfinal/logs/<tag>_<jobid>.out`.
- **Torch → Mac:**
  - Mitran zips the run folders (`zip -r -0`) and downloads them through Open OnDemand.
  - `bash experiments/A100/install.sh ~/Downloads/<file>.zip` installs `.zip`, `.tgz` or `.tar`.
  - `bash experiments/A100/evaluate.sh` prints the table and writes the paired bootstrap vs BM25 to `work/results/metrics.<split>.json`.
- **Paired comparison between two runs:**
  `rerank evaluate <split> runA runB --baseline runA`

### Kaggle

- Used for baseline-study training (`baseline/`): 2 GPU sessions per account, about 30 GPU h per week.
- Account `sanchukb` is blocked until phone verification.

---

## 9. Code map (`src/rerank/`)

| File | What it holds |
|---|---|
| `cli.py` | All commands (`rerank -h`): index, splits, retrieve, groups, fullpool, encode, train, finetune, predict, calibrate, evaluate, rerank/live, baseline, stability |
| `config.py` + `configs/pilot.toml` | Config dataclasses. Paths resolve relative to the config file. `--set a.b=value` overrides |
| `data/bm25.py`, `data/fullpool.py` | BM25 over the course corpus; full-collection pools (`train500`) |
| `data/io.py`, `data/splits.py`, `data/groups.py` | Readers/writers, split definitions (held-out overlap removal), group sampling |
| `models/backbone.py`, `models/lora.py` | Laya / HF encoders, LoRA |
| `models/head.py` | Projection, candidate attention, [SET], ordinal and set heads; variants |
| `train/finetune.py` | End-to-end LoRA fine-tuning (the A100 path). `train/trainer.py`: frozen-feature head training, incl. the RL objective |
| `train/losses.py`, `train/calibrate.py` | Losses; Platt calibration |
| `decision.py` | Expected-F1 decision layer and abstention |
| `eval/metrics.py`, `eval/stability.py` | Metrics, paired bootstrap, Brier/ECE/reliability; permutation stability |
| `systems.py`, `features.py` | Rerank systems for live evaluation; feature caches |

---

## 10. Open items and next actions

1. **Sprint 0:**
   - Mitran resubmits `lr-pointwise-500k-s13` and `lr-core-500k-16k-s13`;
   - download all three Sprint 0 runs, install and evaluate them;
   - compare with the 58k runs. Expect core to keep improving with data and steps.
2. **Ask Mitran:** how many A100 jobs can run at once on Torch, and what is the partition's maximum time per job (`sinfo -o "%P %l"`)?
3. **Build the Nov 26–28 code** (§7) so Sprint 1 starts on Nov 28.
4. **Baseline study:**
   - remaining comparisons 02, 04, 05/07, 06 and the extra baselines;
   - Kaggle account `sanchukb` needs phone verification.
5. **Report:** draft sections as each release lands (baseline first).
6. **Mitran:** delete the old private repo `mitran27/wsfinal-hpc-old-private`.

**Visual version of this plan:** https://claude.ai/artifact/Gbpag3Qj3LWUfhTwboDELN (private).
