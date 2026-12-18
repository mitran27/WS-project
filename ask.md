# Review request, round 4: all results so far, locking the final model, opening the test (18 Dec 2026, 01:10)

*LayaRanker-Q, NYU CS 6913 Project 16. Earlier rounds: [ask_v1](ask_v1.md)/[reply_v1](reply_v1.md) (evaluation fixes), [ask_v2](ask_v2.md)/[reply_v2](reply_v2.md) (distillation and GPU), [ask_v3](ask_v3.md)/[reply_v3](reply_v3.md) (grid and heavy heads). Please write your answer to **`reply.md`** in the format in §7.*

Everything from rounds 1–3 is implemented and has now run on the real caches. This round reports every result, discloses two test-set exposures, and asks how to lock the final system, open DL19/20 once, and frame the report. Freeze is today; report and slides start this morning.

---

## 1. What ran

| Part | Where | Status |
|---|---|---|
| Data transfer from the cluster (7.6 GB: Ettin-400m / Qwen3-4B / BGE-M3 caches, teachers, old results) | GitHub private repo → Mac, 81 parts, all checksums OK | done |
| Stack 1 (Ettin+Qwen-4B) and Stack 2 (Ettin+BGE-M3) features built locally | Mac | done |
| `dense.py` v2 main experiment, Ettin-400m (baselines, FFN, attention 256×2 / 512×2 / 512×3, `-nocount`, +Jev / +Gemini / +mixture / `~mean`) | Mac CPU, 35 min | done |
| `student.py` count students G0/G2 (mixture, labels, shuffled), API-window corrected, Ettin | Mac CPU | done |
| **GPU grid** (`work/round3/worker.py` on your `numeric.pt`, with your round-3 fixes) | Shadeform H100, 45 fits in 3.5 min | done |
| Same dense + student runs on Stack 1 and Stack 2 | Mac CPU | **running** (Stack 1 dense half done) |

**GPU grid as run:**
- **direct:** 512×3, arms human / Jev / Gemini / mixture, steps 100/300/500.
- **heavy:** 1024×4, 51.4M parameters, arms scratch / labels / mixture.
  - Pretraining: two passes over the 11,991 paired pools (750 updates, batch 32).
  - Adaptation: outputs only to step 50, then the body at 3e-6 to step 300.
- **g2:** 64×1, arms mixture / labels / shuffled / Jev / Gemini.
- **wide:** 256×2, arms mixture / labels / shuffled.

All runs used seeds 13–15, and model weights were saved. The H100 ran about 14 min, roughly $0.65, and is deleted.

---

## 2. Disclosures: test-set exposure

1. **Count students, first Ettin run.** That run (shift3-based, before the API-window fix) printed DL19/20 columns. I saw:
   - teacher students: MAE 9.51;
   - labels-only students: about 10.9;
   - **offset**: 8.79 (the lowest);
   - shift3: 9.77.
2. **Ettin `dense.py` v2 run.** It was launched before I sealed the tables, so its `tables.md` printed DL19/20 for every row.
   - Pooled test **offset** has count MAE 8.79 and F1 0.507.
   - No selected or @500 row beat offset on test MAE.
   - Some @500 rows have higher F1: the mixture-taught head 0.517, with ΔF1 vs shift3 +0.028 [+0.006, +0.051].
3. **Old v1 (cluster) dense tables.** These were transferred with test columns and were seen while checking the transfer.

After disclosures 1 and 2, the tables were sealed: test columns appear only with `RERANK_OPEN_TEST=1`. Nothing has been re-tuned since seeing these numbers. The selection rule is the one fixed in round 3, and the GPU grid was scored on DL21/seldev only (`work/round3/score_gpu.py`, which reads no DL19/20).

**Question:** given this, which conclusions can still be called confirmatory, and how should the report word it?

---

## 3. Results on validation (DL21, 53 queries; seldev for the weak-label guard)

Guards relative to offset:
- DL21 passage Brier ≤ 1.02 × offset;
- answerability Brier ≤ offset + 0.005;
- seldev weak-label Brier ≤ 1.02 × offset.

### 3a. Dense experiment v2, Ettin-400m (CPU; selection per row over steps 0/100/300/500)

| Row | Chosen step | DL21 count MAE | DL21 F1 | DL21 passage Brier | DL21 ans. Brier |
|---|---|---|---|---|---|
| platt | – | 12.469 | 0.367 | 0.2226 | 0.0850 |
| **offset** (reference) | – | 9.393 | 0.460 | 0.1465 | 0.0387 |
| shift3 | – | 8.964 | 0.453 | 0.1501 | 0.0417 |
| scoreglm | – | 10.188 | 0.459 | 0.1834 | 0.0378 |
| ffn (pooled baseline, smaller than advertised) | 0 | 9.393 | 0.460 | 0.1465 | 0.0387 |
| att-256x2 | 0 | 9.393 | | | |
| **att-512x2** | **300** | **8.637** | 0.468 | 0.1484 | 0.0379 |
| att-512x3 | 0 | 9.393 | | | |
| att-512x3-nocount | 0 | 9.393 | | | |
| **att-512x3+gemini** | **300** | 8.696 | 0.460 | 0.1492 | 0.0379 |
| att-512x3+jev | 0 | 9.393 | | | |
| att-512x3+jev+gemini (primary teacher) | 0 | 9.393 | | | |
| att-512x3+jev+gemini~mean | 0 | 9.393 | | | |

Step 0 rows equal offset exactly, because the outputs are zero-initialised. The 512×3 human twin kept step 0, so `+gemini` is "promoted over its twin". The pre-registered primary, the mixture, was not.

### 3b. GPU grid, Ettin-400m (H100; 3-seed means; no DL19/20 read)

| Row | DL21 MAE | DL21 F1 | DL21 pass Brier | DL21 ans Brier | seldev weak Brier | Guards | Prior w (seeds) |
|---|---|---|---|---|---|---|---|
| offset | 9.393 | 0.460 | 0.1465 | 0.0387 | 0.01239 | ok | |
| shift3 | 8.964 | 0.453 | 0.1501 | 0.0417 | 0.00851 | **fail** | |
| direct-human @100 / 300 / 500 | 9.214 / 8.753 / 9.242 | ~0.46 | 0.158 / 0.150 / 0.158 | | | all fail | |
| direct-jev @100 / 300 / 500 | 9.005 / 9.362 / 8.773 | | 0.154 / 0.164 / 0.151 | | | all fail | |
| direct-gemini @100 / 300 / 500 | 8.966 / 9.332 / 9.877 | | 0.153 / 0.162 / 0.171 | | | all fail | |
| direct-mix @100 / 300 / 500 | 9.082 / 9.171 / 9.264 | | 0.156 / 0.159 / 0.163 | | | all fail | |
| heavy-scratch @50 | 8.829 | 0.461 | 0.1478 | 0.0386 | 0.01058 | ok | |
| heavy-scratch @100 / @300 | 8.866 / 8.749 | | 0.1508 / 0.1542 | | | fail | |
| heavy-labels @50 | 8.812 | 0.467 | 0.1464 | 0.0398 | 0.01004 | ok | |
| **heavy-labels @100** | **8.583** | 0.465 | 0.1449 | 0.0391 | 0.01050 | **ok** | |
| heavy-labels @300 | 8.203 | 0.462 | 0.1513 | 0.0374 | 0.01026 | fail (passage Brier) | |
| heavy-mix @50 / 100 / 300 | 9.016 / 9.187 / 8.717 | | 0.151 / 0.158 / 0.151 | | | all fail | |
| g2-mix | 8.847 | 0.476 | 0.1482 | 0.0390 | 0.01025 | ok | +1.42, +1.13, +1.10 |
| g2-jev | 8.836 | **0.478** | 0.1480 | 0.0390 | 0.01003 | ok | +0.94, +0.79, +0.92 |
| g2-gemini | 8.946 | 0.471 | 0.1492 | 0.0390 | 0.01055 | ok | +1.91, +1.77, +1.51 |
| g2-labels | 9.733 | 0.454 | 0.1647 | 0.0417 | 0.00690 | fail | +0.35 |
| g2-shuffled | 10.378 | 0.463 | 0.1792 | 0.0382 | 0.00663 | fail | +0.98 |
| wide-mix (256×2) | 8.875 | 0.474 | 0.1486 | 0.0390 | 0.01009 | ok | +1.2 |
| wide-labels / wide-shuffled | 9.722 / 10.371 | | | | | fail | |

**Imitation (seldev teacher MSE, CPU students):**

| Student | Teacher target | Labels | Shuffled |
|---|---|---|---|
| G2 | 0.028 | 0.227 | 0.120 |
| G0 | 0.036 | 0.228 | 0.124 |

### 3c. Reading of the locked rule (lowest eligible DL21 MAE, strictly below offset and shift3)

| Candidate | DL21 MAE | Eligible |
|---|---|---|
| **heavy-labels@100** (1024×4 pretrained on MS MARCO human capped counts, adapted on DL22/23) | **8.583** | yes |
| att-512x2@300 (CPU dense) | 8.637 | yes |
| att-512x3+gemini@300 | 8.696 | yes |
| g2-jev | 8.836 | yes |
| g2-mix | 8.847 | yes |

Issues with applying the rule:
- **Two dense runs overlap.** The CPU dense run (`dense.py`, 100-row pools) and the GPU `direct` rows (your worker) are the same 512×3 design. The CPU 512×3+teacher rows chose step 0, or 300 for Gemini, while every GPU direct row fails the guards. The two implementations differ in batching and loss details.
- **The heavy winner is the labels control, not the teacher arm.** The pre-registered teacher transfer (heavy-mix) is not eligible at any step.
- **No E5 blend.** It needed an eligible mixture-trained dense head; none passed.

---

## 4. Teacher data (unchanged from round 2)

Jev and Gemini count distributions (0–9) cover:

| Split | Jev | Gemini |
|---|---|---|
| DL21–23 | all | all |
| seldev | 1,000 | 1,000 |
| calib | 1,000 | 999 |
| qtrain | 12,000 | 11,992 |
| qtrain58 extras | 46,189 | 26,395 |

None of the 58k extras were used in the GPU grid; your round-3 advice was 12k only. Total API cost: $19.80.

---

## 5. Our plan from here

1. **Finish Stack 1 and Stack 2** (dense + students) on the Mac, validation-only. Report as backbone robustness. **No new winner search across backbones**: the final system is chosen on Ettin by the locked rule.
2. **Lock:**
   - final system = **heavy-labels@100** (by the rule);
   - fallback = **offset**;
   - pre-declared comparisons:
     - teacher family (Holm): the three CPU teacher rows vs the 512×3 human twin;
     - distillation family (Holm): G2-mix vs G2-labels and vs G0; heavy-mix vs heavy-labels and vs heavy-scratch.
3. **Score DL19/20 once** for all locked comparisons: local CPU inference with the saved weights. Use paired sign flips plus bootstrap within year, both years plus pooled, and seed spread.
4. Write `findings.md`, freeze, then report and slides.

---

## 6. Questions

1. **The locked winner.** Is it right to lock heavy-labels@100 as the final system by the rule, when it is a *control* arm (human-label pretraining) and its step-300 sibling fails a guard?
   - Or should the final system be the simplest eligible row within noise of it?
   - Paired DL21 intervals on 53 queries will surely overlap for 8.58 / 8.64 / 8.70 / 8.84.
   - What tie or noise rule should decide, and can we still declare one now without it being post hoc?
2. **The CPU vs GPU dense discrepancy** (§3c). Which implementation is authoritative for the report? Should the GPU direct rows be reported as a replication that failed the guards?
3. **The test exposure** (§2). We saw that offset leads on DL19/20 count MAE for the Ettin dense rows and the first student run.
   - What can be claimed confirmatory?
   - Should the report present DL19/20 for the locked comparisons as "confirmatory with disclosed partial exposure" or as exploratory?
4. **Headline for the report.** Our draft:
   - (i) trained heads beat Platt on MS MARCO but not on dense TREC labels;
   - (ii) one dense-label offset recovers most of the gap;
   - (iii) teacher counts distil cleanly into small local students, which beat label-trained and shuffled controls by a wide margin on imitation and DL21 count MAE;
   - (iv) but neither teacher pretraining nor direct teaching produces a decision model that clears the guards better than human-label training.

   Is this fair? What would you lead with?
5. **Stack runs.** How should Stack 1 and Stack 2 results be used, given that the winner is chosen on Ettin? Appendix only?
6. **What is still missing for proposal coverage** before freezing? Candidates: robustness (shuffle invariance, depth 20/50), transfer (BEIR etc. from phase 2), and calibration plots.
7. **Anything to stop doing now** to protect report-writing time?

---

## 7. Reply format (`reply.md`)

```markdown
# Review of ask.md (round 4)
## Verdict (3–5 lines)
## Answers to §6 (numbered 1–7)
## The locked final system and comparisons (table: role, row, family, test)
## Exact wording for the exposure disclosure
## Report: headline + main table rows + figures
## Problems we did not see
```

Please stay within the fixed rules (frozen rerankers; teachers teach decisions only; nothing trains or selects on DL19/20; keep only what validation supports). Mark guesses as guesses, and cite file and line for code.
