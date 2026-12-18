# Review of ask.md (round 3)

## Verdict

- **Use Shadeform for one large transfer experiment.** Pretrain a 1024×4 attention head on the 11,991 paired Jev/Gemini pools, then adapt it to human judgments on DL22/23. Keep Ettin-400m frozen. See the [GPU training plan](#gpu-yesno-which-run-budget).
- **Use Modal in parallel for the smaller count students.** Assign one seed per GPU. Compare Jev, Gemini, their mixture, human labels and shuffled targets on identical inputs.
- **Keep the 512×3 direct-teaching comparison.** It tests whether the two teachers help on natural DL pools even if pretraining fails to transfer.
- **Choose on guarded DL21 count MAE and report realized cutoff F1 alongside it.** The proposed six-hour Shadeform and three-hour Modal windows cost about $35.54 combined at full use, before overhead. Runtime and gains are unmeasured.

## Answers to §3 doubts

1. **Selection overfitting.** Publishing all rows makes the search visible. It cannot remove the advantage of winning 50 comparisons on 53 queries. A hierarchy still reuses DL21 at every stage. Freeze one backbone, one primary teacher, the checkpoints, controls and tie rule now. If size or learning rate needs tuning, compare DL22 → DL23 and DL23 → DL22, average the two validation years equally, then refit on both. Keep DL21 outside those fits for the final guarded decision. Label this an exploratory extension given earlier DL21 inspection. Lock the selected model and comparisons before opening DL19/20.

2. **Heavy heads.** On 1,024-dimensional Ettin vectors, four width-1,024 transformer blocks have about 50.4M parameters before the input projection, roughly 51.4M overall. A 512×3 head is already about 10M. The architecture uses a 4× feed-forward expansion ([dense.py L119–134](../../src/rerank/q/dense.py#L119-L134)). There are only 158 independent training pools for the count and answer losses. Use 256×2 as the small comparison and 512×3 as the existing teacher comparison. A 1024×4 scratch row earns a place only as the control for an equally large pretrained model.

3. **Domain gap and transfer.** Training pools keep known positives and sample distractors, while DL uses the highest-scoring passages ([splits.py L174–198](../../src/rerank/data/splits.py#L174-L198), [llmteach.py L35–45](../../src/rerank/q/llmteach.py#L35-L45)). Compare the same decision body after teacher pretraining, human-count pretraining and a random start. First train only the new outputs. Then allow small updates to the decision body. Compare all three arms at steps 50 and 300. An advantage at 50 that disappears by 300 suggests the transferred features helped initially. An advantage that survives both comparisons makes a stronger case for transfer. Use the 256×2 fallback below if the large comparison cannot finish.

4. **Data and GPU value.** Start with 12k. The [round 2 pilot](reply_v2.md) put the change from 12k to 38k at −0.006 MAE, with a paired 95% interval of −0.029 to +0.018. That was a score student, so heavy-head scaling remains untested. Of the [46,189 Jev extras](ask_v2.md#L26-L32), 26,395 have both answers. Together with 11,991 that gives **38,386 usable mixture pools**. Adding Jev-only examples changes both size and supervision. If scale matters, use nested random subsets from the paired population and a separate Jev-only comparison at equal sizes. The final quartile of the sorted extras file has zero paired answers.

5. **Lead with count MAE and put realized cutoff F1 beside it.** A guarded MAE win with lower F1 qualifies as a count improvement. Describe the F1 cost explicitly. Reserve a claim of better return decisions for higher realized F1. Show abstentions, correct empty returns and missed answerable queries as counts. DL21 has only two zero-positive pools, so one query moves empty-pool recall by 50 percentage points.

6. **Ensembles.** Averaging calibrated probabilities across backbones is legitimate under rule 1 if each prediction is joined by query and passage ID, coverage is identical, and Ettin alone fixes the order. Never average raw scores or match by rank position. Use three matched seeds first. Report the average of per-seed metrics separately from metrics after averaging probabilities. Their cutoffs can differ ([dense.py L369–372](../../src/rerank/q/dense.py#L369-L372), [L452–457](../../src/rerank/q/dense.py#L452-L457)).

7. **If time halves**, protect offset, shift3, one human-only attention head, its three teacher variants, G0 mixture, and G2 mixture versus labels and shuffled targets. Finish matched seeds before adding sizes. If E2 cannot finish all three arms, report it as incomplete.

8. **What cannot move.** Fixed ordering and a fixed candidate set leave ordinary full-ranking MRR, nDCG and Recall@100 unchanged. The 11 cutoff biases can change returned length, F1 and abstention, but leave the probabilities, expected count and Brier scores unchanged. A strict MAE gate can never promote that policy. Report it separately under a predeclared F1 comparison. A positive scale plus shift can change both count and F1 ([dense.py L160–174](../../src/rerank/q/dense.py#L160-L174), [L206–230](../../src/rerank/q/dense.py#L206-L230)).

## The grid you would pre-register

Use seeds 13, 14 and 15. Average each query’s metric across seeds. Require strict DL21 MAE improvement over the incumbent and the matched control, with judged passage Brier and seldev weak Brier each ≤ 1.02× offset and answerability Brier ≤ offset + 0.005. Keep the incumbent on ties. Treat shift3 as a comparator even when it fails a guard. Offset remains the eligible fallback ([dense.py L46–51](../../src/rerank/q/dense.py#L46-L51), [L406–431](../../src/rerank/q/dense.py#L406-L431)).

| Stage | Rows | Selection rule | Compute | Keep/cut |
|---|---|---|---|---|
| Baselines | Platt, offset, shift3, score GLM | Same pools and cutoff policy. Apply guards to learned additions | CPU | Keep |
| E1 | Pooled FFN, 256×2, 512×3 | Fix LR 0.0001 and steps 0/100/300/500. Reuse the 512×3 human row below | CPU | Keep |
| Direct teaching | 512×3 human, +Jev, +Gemini, +50/50 | Mixture is primary. Singles are named contrasts. Same nine thresholds and weight 0.5 | Existing CPU runs or Shadeform | Keep |
| E4 | Score-only G0 and 64×1 G2, plus 256×2 if time allows | Compare mixtures to their own labels and shuffle. Require G2 to beat G0 and the larger student to beat small G2 | CPU for G0, Modal for vectors | Keep small G2 first |
| E2 | 1024×4 mixture, labels, scratch | Require transfer to beat both controls and the simpler incumbent | Shadeform | One matched size |
| E5 | Equal average of eligible dense and student probabilities | One fixed blend, same IDs, must beat both parents | CPU | Conditional |
| E6/E7 | Cutoff biases and three-seed probability ensemble | Separate diagnostics, no further winner search | CPU | Appendix |
| E3 and remaining grid | 2,000 steps, extra widths, five seeds, cross-stack sweep | Adds many selection opportunities | — | Cut |

**Why pick the mixture in advance?** On the saved DL21 windows Jev had lower capped-count MAE than Gemini (1.99 vs 2.27), while the mixture had the lowest nine-threshold Brier (.167 vs .183 and .180). The latter matches the auxiliary objective. The mixture’s capped MAE was 2.08. These are [teacher diagnostics](reply_v1.md), separate from the student’s uncapped top-100 performance. Jev and Gemini also fall on opposite sides of the capped judged means on DL22/23. Preserve the two single-teacher rows so the report can explain what averaging did.

## GPU: yes/no, which run, budget

**Yes, for two parallel training jobs.** The expensive question is whether a large head can learn useful interactions among passages from the teacher distributions. The smaller students test how much of that benefit a cheap model can retain. The two jobs share cached inputs and can finish independently. All settings below are proposed starting values.

### What the GPUs train

```text
Frozen Ettin-400m → cached 1,024-dimensional pair vector and raw score per passage
  ├─ raw score → fixed report order throughout
  └─ vector + standardized score → projection → attention across valid candidates
       ├─ 32-passage pretraining → masked mean + log pool size → 10 count logits
       └─ 100-passage adaptation → candidate corrections + one shared pool shift
            → calibrated probabilities → count, P(any), expected-F1 cutoff
```

**Prepare one private numeric package.** Join each saved distribution by query ID and ordered passage IDs, retain pools where both answered and exclude the calib overlap. Use up to 32 rows and a validity mask. Store training-only score normalization, vector order, masks and split hashes. Include DL22/23 human targets for adaptation. Keep DL21 and seldev judgments local and leave DL19/20 out. No passage text or new API calls are needed. See [student.py L64–101](../../src/rerank/q/student.py#L64-L101) and [prepare.py L30–68](../../work/round3/prepare.py#L30-L68).

**Use the saved probabilities in two ways.**

- For pretraining, average the ten probabilities bin by bin, `t = (Jev + Gemini) / 2`. Minimize `−Σ t[c] log softmax(logits)[c]`. The final class absorbs all counts ≥9. Derive window answerability from `1 − p[0]`. A teacher gives one count distribution per query. It never assigns a passage label.
- For direct teaching, compute the head’s count distribution over the exact teacher window using its passage probabilities. Match the teacher’s nine tail probabilities `P(count ≥ k)` for k = 1…9. Add 0.5 times their mean squared difference to the human passage, log-count and answerability losses. Keep the full-pool human count uncapped ([dense.py L166–203](../../src/rerank/q/dense.py#L166-L203)). At inference the learned head needs only the frozen reranker.

### Shadeform H100 · large decision head

1. **Time the first 100 updates of each phase.** Use one GPU, BF16 for the transformer, FP32 for probability calculations and losses, AdamW with decay 0.01, and gradient clipping at 1.0. Use eight attention heads, width 1,024, four blocks, feed-forward width 4,096 and masked mean pooling. Retain the same input projection and normalization across phases.
2. **Pretrain six models.** For each of seeds 13, 14 and 15, train one mixture model and one human-count model. The latter uses one-hot `min(judged count, 9)` on the same window. Use identical batch order, batch 32, LR 0.0001 and two shuffled passes through every pool. That is 375 updates per pass with the short final batch, or 4,500 updates across the six models.
3. **Adapt nine models.** Add a fresh random body per seed as the third control. Remove the count classifier and attach zero-initialized candidate and pool outputs on top of the human-calibrated offset. On the 158 DL22/23 queries use batch eight and human losses alone. Train outputs at 0.00003 for 50 steps, then also train the projection and attention layers at 0.000003 through step 300. Save steps 0/50/100/300. This adds 2,700 updates. Compare the teacher model against both controls at each common step.
4. **Protect the direct comparison.** Reuse completed 512×3 controls if they have the same data, loss and seed policy. Otherwise run the four direct variants together, three seeds each, batch eight, LR 0.0001, steps 0/100/300/500. This adds 6,000 updates. If the time estimate is too high, move E2 to 256×2 for all three arms before viewing validation results. If that still cannot finish, keep the direct comparison and drop E2.

### Modal L40S · count students

Use three independent workers if capacity allows, one per seed, with the same data on each. A worker runs its targets sequentially. This parallelizes seeds without synchronizing gradients.

| Student | Targets per seed | Suggested schedule | Total fits |
|---|---|---|---:|
| G2, 64×1, four heads | Mixture, labels, shuffled mixture, Jev alone, Gemini alone | AdamW, LR 0.001, batch 64, 1,000 updates | 15 |
| Larger G2, 256×2, eight heads | Mixture, labels, shuffled mixture | AdamW, LR 0.0003, batch 64, 1,000 updates | 9 |

Use identical batches within a seed and one fixed permutation for each shuffled control. The 24 fits total 24,000 updates. Run the first three targets on all seeds before adding singles or width. Skip fits already completed under identical settings. The [small student](../../src/rerank/q/student.py#L145-L158) combines pooled candidate features with valid pool size.

**Turn imitation into decisions locally.** Freeze the student. Let S and R be the student and shift3 expected capped counts on the same window. Fit one coefficient w on DL22/23 using the three human losses and penalty `0.001 w²`. Add `w × [log1p(S) − log1p(R)]` to every shift3 logit. Zero restores shift3 ([student.py L200–225](../../src/rerank/q/student.py#L200-L225)). Compute uncapped count by summing the resulting probabilities, P(any) from their complement product, and the exact expected-F1 cutoff over 0–10 in report order. A lower teacher-imitation error alone earns no promotion.

### Budget and order of work

| Allocation | Proposed time box | Cost at full use | Suggested budget including overhead |
|---|---|---:|---:|
| Shadeform, $50 available | One H100 × 6 hours at [the team’s $2.70/h quote](ask.md#L32-L35) | $16.20 | $20 |
| Modal, $30 available | Three L40S workers × 3 hours each, two physical CPU cores and 8 GiB per worker | ~$19.34 | $24 |
| Combined | Jobs overlap in wall time | **~$35.54** | **$44 of $80** |

The Modal estimate uses [published per-second rates](https://modal.com/pricing) for one L40S, CPU and memory, about $2.15 per worker-hour at the stated usage. Actual usage, startup, idle time and transfers can change the bill. Use [at most three containers](https://modal.com/docs/guide/scale), no automatic retries and a [three-hour timeout per seed call](https://modal.com/docs/guide/timeouts). Track total spend separately because timeouts apply per attempt. Set an expiry on the Shadeform instance and release it after retrieving the checkpoints.

**Within the stated 12 hours**, reserve hour 1 for data checks and a small overfit test, hours 2–7 for parallel training, hours 8–10 for local scoring and paired comparisons, and the last two hours for verification and the freeze. Stop on mismatched windows, nonfinite losses or a projected deadline miss. Save each checkpoint with seed, target, model settings, score normalization and manifest hash. Freeze the chosen model before the held-out evaluation.

**Implementation gap.** The [local worker prototype](../../work/round3/worker.py#L55-L74) samples 500 heavy batches with replacement across steps. The proposed two complete passes require shuffled epoch sampling. Its [direct variant is 256×2](../../work/round3/worker.py#L98-L113) and its [output loop saves predictions only](../../work/round3/worker.py#L158-L169). Set the direct comparison to 512×3 and persist model weights before relying on it for the freeze. The [main count distribution code](../../src/rerank/q/dense.py#L179-L198) also creates CPU tensors. A CUDA port should allocate them on the input device and check agreement against the CPU reference.

## Report: which rows form the main table

Show **offset → shift3 → human-only 512×3 → +Jev / +Gemini / +mixture → G0 and G2 mixture with the G2 labels control → E2 scratch / labels / mixture → locked final system**. Collapse duplicate rows. Include the selected step, DL21 MAE and guard status, then DL19, DL20 and pooled MAE and F1, abstentions and seed spread. Keep validation and test columns visually separate. Show all rejected rows and fixed final checkpoints in the appendix.

For direct teaching, compare Jev, Gemini and their mixture to the same human-only head. Use one Holm family for those three paired count-MAE tests. For distillation, predeclare a second family with G2 mixture versus labels and versus G0, plus E2 mixture versus labels and versus scratch if E2 finishes. Average metrics across matched seeds first, bootstrap queries within year and use [paired sign flips and Holm](../../src/rerank/q/report.py#L122-L139). Present the locked winner’s difference from the fallback with an interval. Do not choose another winner after seeing either test year.

## Problems we did not see

1. **Keep the corrected window rule.** The API uses stable descending scores, while the report rounds scores and breaks ties by descending passage ID ([llmteach.py L35–45](../../src/rerank/q/llmteach.py#L35-L45), [decide.py L95–98](../../src/rerank/q/decide.py#L95-L98)). The local [passage-ID check](../../work/round3/prepare.py#L48-L58) found different membership in **31/76 DL22, 28/82 DL23, 23/53 DL21 and 287/1,000 seldev** pools. The latest [student view](../../src/rerank/q/student.py#L104-L132) reconstructs the API window and maps it to report order. Carry that mapping into both GPU jobs. Assert ordered ID agreement wherever a saved teacher target exists.
2. **Check loss and cache identity.** The probability must be positive before taking its log. In [dense.py L171–174](../../src/rerank/q/dense.py#L171-L174), the parentheses around `-torch.expm1(L)` matter. Reject nonfinite losses and gradients. The [dense](../../src/rerank/q/dense.py#L414-L419) and [student](../../src/rerank/q/student.py#L257-L268) cache names include version tags but omit hyperparameters. Reuse only checkpoints with matching settings.
3. **The pooled FFN is smaller than its advertised control.** Its two body matrices have about 0.79M weights versus 9.44M for the 512×3 attention body ([dense.py L125–130](../../src/rerank/q/dense.py#L125-L130)). Label it a pooled baseline. To match body weights at width 512, use a 6,144-unit hidden layer between the 1,024-input and 512-output projections.
4. **Separate selection from test reporting.** Both drivers include the test splits in normal execution ([dense.py L384–391](../../src/rerank/q/dense.py#L384-L391), [student.py L237–245](../../src/rerank/q/student.py#L237-L245)). Use a validation-only path until choices are locked. Save the selected weights, normalization and prior coefficient. Cached split predictions alone cannot score a new query. The [student promotion flag](../../src/rerank/q/student.py#L298-L305) checks shift3 only, so verify the matched-control comparison separately.
