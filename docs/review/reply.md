# Review of ask.md (round 4)

## Verdict

- **Record `heavy-labels@100` as the DL21 selection. Hold final scoring until its weights are verified.** The worker saved step-100 predictions but wrote the heavy weights at step 300.
- **Keep `offset` as the declared fallback.** If the selected checkpoint cannot be recovered, report its test result as unavailable. Step 300 failed a guard.
- **Lead with the gain from dense calibration and the limits of teacher transfer.** The small student learned the teachers’ count behaviour. Human pretraining gave the lowest eligible validation MAE.
- **Keep the report selection closed and disclose test exposure.** For the follow-up on improving accuracy with spare compute, see [the separate experiment below](#how-to-improve-accuracy-with-spare-compute).

## Answers to §6

1. **Lock the selection rule and distinguish it from checkpoint availability.** Under the [round 3 protocol](../../work/round3/protocol.md#L3-L9), the lowest eligible MAE wins. Training on human counts is a valid candidate under that rule. The extra requirement to beat the human controls governs the claim that teaching helped. The [round 3 grid](reply_v3.md#L28-L39) primarily described the teacher comparison, so describe the control’s eligibility as your reading of the rule. Avoid calling the precise winner preregistered.

   At step 100 the heavy labels model clears all three limits. At 300 the passage Brier is .1513 against a limit of about .14944. That disqualifies step 300 alone. The step-100 advantage over `att-512x2@300` is **0.054 MAE**, with **0.003 lower F1** ([validation results](ask.md#L60-L74), [heavy checkpoints](ask.md#L88-L93)). Use full precision and retain the simpler or earlier row only on an actual tie. A one-standard-error rule introduced now would be post hoc. Show the paired interval for the difference if the aligned predictions are available. Overlap between two marginal intervals cannot settle that question.

2. **Use CPU v2 for the original direct-teaching comparison.** It contains the designated human twin, step-zero fallback and all three teacher rows. Report the GPU version as an implementation sensitivity check. All 12 trained GPU direct checkpoints failed at least one guard. In particular, the CPU Gemini promotion did not reproduce.

   The CPU head receives raw scores ([dense.py L336–351](../../src/rerank/q/dense.py#L336-L351)). The GPU head receives qtrain-standardized scores and uses BF16 autocast ([prepare.py L33–35](../../work/round3/prepare.py#L33-L35), [L57–63](../../work/round3/prepare.py#L57-L63), [worker.py L117–124](../../work/round3/worker.py#L117-L124)). Both use similar query sampling and human losses. These differences prevent attributing the discrepancy to hardware alone. Do not pool the runs as six seeds or choose the better backend per teacher.

3. **Use “exploratory evaluation with partial test exposure.”** The team can accurately say the GPU validation scorer used DL21 and seldev, with prior fitting on DL22/23 ([score_gpu.py L13–27](../../work/round3/score_gpu.py#L13-L27), [L44–79](../../work/round3/score_gpu.py#L44-L79)). It can separately identify comparisons specified before any relevant outcomes were seen. The [original proposal’s two architecture tests](../../proposal.md#L74) could retain their original status only if dated records establish that the models, seeds, outcomes, subpools and analysis were fixed and followed before exposure. That status does not extend to the later count grid. A final analysis lock prevents further choices based on test outcomes. It cannot restore an untouched test set.

4. **Lead with what changed on the same queries.** On DL21, the global offset reduced Platt MAE by 3.076, from 12.469 to 9.393. The selected heavy head reduced it by a further 0.810 to 8.583. The offset accounts for about **79% of that observed reduction**. This is a validation decomposition, with no claim yet about heavy-model transfer to DL19/20.

   The [corrected CPU student table](../../work/student/ettin-reranker-400m-v1-L512/tables_qtrain.md#L5-L14) gives a clean comparison. G2 mixture achieved **.0281** teacher MSE versus .2270 for labels and .1200 for shuffled targets. Its DL21 MAE was **8.844** versus 9.735 and 10.381. The gain over the score-only mixture was much smaller, **0.092 MAE**. Use these CPU numbers together. The GPU G2 mixture’s 8.847 belongs to a separate run. Gemini beat its CPU human twin, the primary mixture stayed at offset, and no heavy mixture checkpoint passed. That supports a specific conclusion about how teaching was used. A blanket claim that trained heads fail on TREC contradicts DL21, and the selected heavy model’s test result is still unknown.

5. **Use both stacks as robustness checks.** Finish existing jobs if they do not delay the freeze. In the main text give one sentence on whether the direction of the same within-stack comparisons holds. Put each stack’s own offset, human twin, teacher mixture and matched students, including failures, in one appendix table. Keep the order fixed to Ettin, verify passage-ID alignment and use each stack’s own guards. No cross-stack winner or ensemble.

6. **Protect the proposal’s original evidence.** Keep the labels-only hurdle versus pooled FFN on judged-passage Brier and hurdle versus independent attention on fully judged subpool F1 in their original two-test Holm family. The new dense head uses independent Bernoulli outputs and can change probability order even though raw-score ranking stays fixed ([dense.py L136–148](../../src/rerank/q/dense.py#L136-L148), [L160–163](../../src/rerank/q/dense.py#L160-L163)). It does not establish the hurdle claim.

   Prioritize ranking identity by query and passage ID, judgment coverage, reliability with bin counts, risk at matched coverage, and eligible empty-pool counts. Retain fixed ten, the calib threshold, expected F1, and the earlier matched teacher and RLCD continuations. If weights are available, check shuffle and padding invariance and recompute the head at depths 20/50 on validation only. Truncating top-100 predictions misses context changes. Reuse the existing ranking, cost and transfer evidence with its original model names, including FreshStack, BEIR, BRIGHT and NevIR. Label unavailable checks explicitly ([proposal.md L64–90](../../proposal.md#L64-L90)).

7. **For the report, finish artifact verification, the locked analysis and writing.** No additional widths, seeds, teacher mixtures, guard changes, 58k expansion or E5 blend. E5 required two eligible parents. The mixture dense row retained the fallback. Keep the already viewed mixture @500 F1 result in the appendix as an exploratory observation. Its quoted interval compares against shift3, while its observed difference from offset is only +.010 and needs its own paired interval ([ask.md L39–45](ask.md#L39-L45)).

## The locked final system and comparisons

| Role | Row | Family | Test |
|---|---|---|---|
| Validation selection | Ettin `heavy-labels@100`, seeds 13–15 | Final estimate | Paired MAE and F1 differences from offset, conditional on checkpoint recovery |
| Fallback | `offset` | Reference | Report regardless of outcome. Use if the selected system is unavailable |
| Calibration and size | Platt, shift3, CPU `att-512x2@300` | Descriptive | Same pools, same cutoff, guard status shown |
| Primary direct teacher | CPU `512×3+mix@0` versus human `512×3@0` | Direct Holm, 1 of 3 | Identical predictions, ΔMAE 0, p = 1 |
| Other direct teachers | CPU Jev @0 and Gemini @300, each versus human @0 | Direct Holm, 2 of 3 | Jev also ties exactly. Gemini compares selected policies at different steps |
| Distillation | Corrected CPU G2 mixture versus G2 labels and versus G0 mixture | Distillation Holm, 2 of 4 | Paired count MAE, same implementation and API window |
| Heavy transfer | Heavy mixture versus labels and versus scratch | Distillation Holm, 2 of 4 | No eligible trained mixture checkpoint. Follow the failure rule below |
| Diagnostics | Shuffled targets, single-teacher students, GPU direct, wide, @500, ensembles, stacks | Appendix | Show validation, coverage and seed spread. No winner changes |

**Heavy transfer needs an explicit failure rule.** The [earlier plan](reply_v3.md#L69-L72) called for comparisons at common steps. The [GPU scorer](../../work/round3/score_gpu.py#L37-L43) lists trained checkpoints and supplies no selected mixture policy. Report that the validation gate failed. If an earlier written rule explicitly maps failed heavy arms to offset, label those comparisons as fallback-policy comparisons. Otherwise mark the two selected-model contrasts unavailable, retain four slots for Holm with conservative p = 1 placeholders for adjustment only, and show the common-step DL21 results descriptively. Do not relabel offset as a trained teacher or silently shrink the family.

**For the final analysis**, freeze a manifest before displaying any more test outcomes. Record rows, steps, seeds, checksums, score normalization, prior coefficients, ordered IDs, metric definitions and missing-checkpoint handling. Join on year and query ID, average each query’s metric over seeds, then take paired differences. Report both years and their query-weighted pool, seed spread, pointwise 95% intervals from resampling queries within each year, and two-sided paired sign flips with Holm adjustment on pooled MAE. F1 is secondary. The [existing helper](../../src/rerank/q/report.py#L122-L139) resamples a single array, so stratify the pooled bootstrap explicitly. Averaging probabilities before cutoff gives a separate ensemble ([dense.py L369–372](../../src/rerank/q/dense.py#L369-L372), [L452–456](../../src/rerank/q/dense.py#L452-L456)).

## Exact wording for the exposure disclosure

> During development we viewed DL19/20 results from earlier cluster tables, the first Ettin student run before the passage-window correction, and the Ettin dense v2 run. These included the offset baseline’s lead on count error among the inspected rows and a higher F1 for an unselected mixture checkpoint. We subsequently hid the test columns in the reporting tables. The CPU pipelines still computed test metrics. We used DL22/23 for dense fitting, DL21 for checkpoint selection and seldev for the weak-label guard. We did not retune in response to the displayed test results. The GPU validation scorer used no DL19/20 inputs. We treat the extended analysis as exploratory because related test outcomes were already known.

After the manifest is frozen, add “We fixed the final comparisons and handling of unavailable checkpoints before displaying further DL19/20 results.” If recovery fails, add “The selected step-100 model was available only as validation predictions. We report the declared offset fallback on DL19/20 and leave the selected model’s test result unavailable.”

## Report: headline + main table rows + figures

**Suggested headline** — *A single calibration shift captured most of the DL21 count improvement. Small students learned teacher behaviour, while human-label pretraining achieved the lowest eligible count error.*

Use a separate panel for the original proposal tests. In the extension table, show Platt, offset, shift3, 512×2, the 512×3 human/Jev/mixture tie in one row, Gemini, G0 mixture, G2 labels/shuffled/mixture, and heavy scratch/labels/mixture. Show step, eligibility, DL21 MAE and F1 alongside clearly separated DL19/20 results. Use “unavailable” for missing models. Explain that ordinary top-100 counts and F1 use judged-positive proxies, while passage Brier masks unjudged rows ([dense.py L211–230](../../src/rerank/q/dense.py#L211-L230)).

1. **Validation trade-off.** Plot DL21 MAE against passage Brier, mark the guard and distinguish failures of the other guards. Connect the three heavy-label checkpoints so readers can see why 8.203 was rejected.
2. **Teacher transfer.** Put seldev imitation error and DL21 count MAE side by side for the matched CPU students. Include the score-only student.
3. **Decision quality.** Pair reliability curves with bin counts and risk–coverage curves. Show the number of empty pools, successful abstentions and missed answerable queries. Keep validation and test results in separate panels.

## Problems we did not see

1. **The saved weights do not identify the winning checkpoint.** Inside the loop the worker saves predictions at each stop. It copies weights to FP16 only after the loop and writes one `.pt` per arm and seed ([worker.py L115–133](../../work/round3/worker.py#L115-L133), [L164–172](../../work/round3/worker.py#L164-L172)). The local heavy files follow that layout. The heavy weights are therefore @300, including scratch, whose eligible step was 50. Direct weights are @500. The CPU [dense snapshots](../../src/rerank/q/dense.py#L330-L336) and [student caches](../../src/rerank/q/student.py#L257-L274) also hold split predictions. They can support metrics on already-scored rows, but cannot score new inputs.

   **Recovery order.** Look for a separately saved @100 state for each seed. If none exists and time permits, the only rerun worth considering is a fixed replay of the original labels recipe through step 100, saving full-precision states in a fresh directory. Preserve the actual sampler, inputs, precision and seeds. The worker skips existing prediction filenames. Compare every seed’s DL21 and seldev predictions and recomputed guards against the archived arrays before using any recovered state. Document numerical tolerance before replay. A materially different replay is a new result. If equivalence cannot be established by freeze, keep the original validation result and use the fallback.

2. **Correct the training description.** The [early protocol](../../work/round3/protocol.md#L7) says 500 updates. The [later plan](reply_v3.md#L69-L71) proposed two complete shuffled passes. The worker actually drew 750 random batches of 32, without replacement inside each batch and with possible repeats across batches ([worker.py L51–68](../../work/round3/worker.py#L51-L68)). Report **24,000 pool draws from 11,991 eligible pools**. Expected unique coverage is about 86.5% per seed under this sampler, an estimate rather than a measured count. Do not change sampling during recovery.

3. **The seal controls display.** The CPU drivers load test splits and write metrics before the table formatter checks the environment variable ([dense.py L386–387](../../src/rerank/q/dense.py#L386-L387), [L448–495](../../src/rerank/q/dense.py#L448-L495), [student.py L239–240](../../src/rerank/q/student.py#L239-L240), [L285–321](../../src/rerank/q/student.py#L285-L321)). Call the next step a single locked reporting pass. The distinction matters for the stacks too.

### How to improve accuracy with spare compute

**First try a 50/50 average of the passage probabilities from `heavy-labels@100` and `@300`.** Step 100 has better passage calibration. Step 300 has lower count error. The saved predictions already cover both steps. This idea came after seeing DL21, so it belongs in a new exploratory experiment. Keep the [original selection and E5 rules](../../work/round3/protocol.md#L3-L9) intact. Ranking stays frozen.

#### 1. Check the count gain before renting a GPU

For each seed 13–15, align queries, passage IDs and valid masks. Within that seed use `p = (p100 + p300) / 2` from the archived DL21 and seldev arrays. Score each seed, then average metrics. The [worker saves probabilities](../../work/round3/worker.py#L76-L96), the [scorer identifies the arrays](../../work/round3/score_gpu.py#L36-L43) and [dense.py defines seed averaging](../../src/rerank/q/dense.py#L369-L372). Use one fixed weight. This borrows the checkpoint idea from [Huang et al.](https://openreview.net/pdf?id=BJYwwY9ll) without their cyclic training schedule.

| Metric | Step 100 | Step 300 | Approximate upper bound for 50/50 | Target |
|---|---:|---:|---:|---:|
| DL21 count MAE | 8.583 | 8.203 | **8.393** | < 8.583 |
| DL21 passage Brier | .1449 | .1513 | **.1481** | ≤ .14944 |
| seldev weak Brier | .01050 | .01026 | **.01038** | ≤ .01264 |

I calculated these bounds from the [rounded results](ask.md#L80-L96). The combined model has yet to be scored. Predicted count is a sum, so the blended count is the midpoint. Its absolute error cannot exceed the mean of the two absolute errors. The same inequality holds for squared probability errors with identical masks. That implies at least about **0.19 lower MAE on these 53 queries**. It says nothing about a new year.

**The remaining risk is answerability and cutoff quality.** Recompute `1 − product(1 − p)`, the best expected-F1 prefix from 0 through 10, realized F1 and abstentions with the [unchanged evaluator](../../src/rerank/q/dense.py#L206-L230). Check answerability Brier against offset + .005 (about .0437). Compare F1 with .465 at step 100. Neither follows from the bounds. A failed guard ends this candidate. Log any F1 loss as a trade-off.

#### 2. Spend GPU time on transfer across years

| Where | Proposed training work | Initial spending limit |
|---|---|---:|
| Shadeform H100 | Recover the three original seeds first. For the experiment, save both steps and reuse each seed’s pretrained body for DL22 → DL23 and DL23 → DL22. That gives six new adaptations. | $5 |
| Modal L40S | If the average holds up, run four inner folds for each training year and seed to train the teacher correction below. That gives 24 short adaptations, parallel by seed. | $5 |

These are suggested caps against the stated $50 and $30 budgets. Check projected spend after the first fit. The team [reported 45 fits in 3.5 minutes](ask.md#L15-L28). There is little reason to spend the full balance on another width sweep with [158 dense training queries](ask_v3.md#L49-L53).

Use the 1024×4 human-count head and 750 pretraining batches of 32. Save the full state **before** dense adaptation. Restart every fold from there. Use batch 8 and output learning rate 3e−5. Unfreeze the body after step 50 at 3e−6 ([worker.py L55–68](../../work/round3/worker.py#L55-L68), [L98–133](../../work/round3/worker.py#L98-L133)).

**Rebuild each fold.** The [current package fits the offset on both years](../../work/round3/prepare.py#L41-L45) and the [worker joins both years](../../work/round3/worker.py#L154-L161). Fit the offset, shift3 and model only on that fold’s training queries. Keep held-out labels local. Treat the years as development checks because both informed earlier work.

**Continue to Modal only if** the average lowers MAE against step 100, offset and shift3 in both directions and passes the [three original Brier limits](ask.md#L51-L56) relative to the fold’s offset, using the held-out year in place of DL21. Report paired differences by query, F1 and abstentions. If gains depend on a single year, save the credits and examine signed count errors by true count and judgment coverage.

#### 3. Give Jev and Gemini one specific job

**Test whether the small student can improve cutoff F1 while preserving the count gain.** G2-Jev reached .478 F1 and G2-mixture .476, versus .465 for the selected heavy model. The wider student reached .474 and every heavy mixture failed a guard ([validation rows](ask.md#L91-L100)). My hypothesis is that the teacher adds useful information about how many results to return after the human model has learned passage probabilities.

Reuse the frozen G2 student trained on the 50/50 Jev–Gemini count distribution. On the [same 32 passage IDs](../../src/rerank/q/student.py#L104-L132), compute the student’s expected capped count `S` and the averaged heavy model’s expected capped count `R`, both with a 9+ bin. Adapt the [existing one-coefficient prior](../../src/rerank/q/student.py#L200-L225) to add `w × (log1p(S) − log1p(R))` to each valid heavy logit. The final count still sums all 100 passage probabilities. Teachers supply only count distributions.

Fit `w` on predictions from the four inner folds using the existing three human losses and penalty. Each query’s base prediction must come from a fit that excluded it. Freeze `w` before evaluating the other year. Compare with `w = 0`, G2-labels and G2-shuffled under identical fitting. I would pursue the teacher version only if it improves F1 without worsening MAE in both directions, clears all guards and beats the matched controls. Otherwise keep the simpler average for follow-up if it passed. Leave DL19/20 out of this work. A generalization claim needs fresh, independently judged queries.
