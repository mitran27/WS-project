# Review of ask.md (round 2)

## Verdict

- **Spend $0 on GPU training before the freeze.** Finish U1 and run G2 on the paired 12k caches. Use the score-only student below as the baseline to beat.
- A local count prediction at inference satisfies rule 2. Under [rule 1’s head-only wording](ask_v1.md#L21-L27), freeze every reranker. U1, U2 and G2 can all transfer teacher behaviour to unseen queries.
- Skip the 38k text fine-tune, G3 as written, G4 and G5. If there is time for one rented experiment, cache frozen text features once on the same 12k.
- Resolve the answerability loss first. Its numerical treatment changed the validation baseline more than tripling the student’s training set did.

## Ranking of G1–G5 (+ yours)

GPU times and costs are **planning guesses**, using [your rates](ask.md#L39-L46). CPU evaluation and data transfer also count against the deadline. No GPU was rented.

| Rank | Run | Value to the report | GPU h | Cost | Main risk |
|---|---|---|---:|---:|---|
| 1 | G2, cached vectors | Do pair embeddings add information beyond scores? | 0 | $0 | Cache arrival and RAM |
| 2 | G0, scores only, run below | Measures imitation and decision gains separately | 0 | $0 | Weak evidence of transfer |
| 3 | G1, frozen text variant | Tests joint reading of the pool at equal data | 1–2 A100 | $1.36–2.72 | Frozen features may miss counting cues |
| 4 | G3, Laya | Useful proposal comparison after conversion | 0.5–1 A6000 | $0.25–0.50 | Different target construction |
| 5 | G1, 38k with encoder updates | Tests a separate text student | 8.4 A100 or 4.2 H100 | ~$11.4 | Six fits, no matched 38k vector cache, frozen-backbone constraint |
| 6 | G4 | Adds breadth | 1–3 A100 | $1.36–4.08 | Transfers and stacking displace evaluation |
| 7 | G5 | Outside rule 1, no guaranteed upper bound | 0 planned | $0 | Changes the research question |

### What the CPU pilot found

I used frozen Ettin-400m scores, human calib labels for Platt, DL22/23 to fit the decision rule, and **53 DL21 queries for exploratory validation**. No DL19/20 files, API calls or vectors entered this pilot. G2 awaits the vectors. The first metric measures imitation on seldev, averaging squared differences from the mixture over nine tail probabilities. The second scores the same model against judged DL21 events in the saved window. MAE and F1 cover the full top 100 after applying the prior in answer 3. The diagnostic substitutes the saved API distribution for the student on DL22/23 and DL21.

| Input to the decision rule | seldev teacher MSE ↓ | DL21 window Brier ↓ | DL21 count MAE ↓ | DL21 F1 ↑ |
|---|---:|---:|---:|---:|
| v2 `shift3` alone | .0853 | .1564 | 8.787 | .4682 |
| 12k constant training distribution | .1178 | .4044 | 9.734 | .4645 |
| 12k human labels | .2276 | .6663 | 9.079 | .4714 |
| 12k shuffled teacher | .1192 | .4131 | 9.736 | .4645 |
| **12k distilled G0** | **.0360** | **.1394** | **8.728** | **.4710** |
| 38k distilled G0 | .0356 | .1397 | 8.722 | .4710 |
| Actual API mixture, diagnostic only | — | .1675 | 8.150 | .4736 |

**G0 learned to imitate. The downstream gain is uncertain.** For 12k versus `shift3`, MAE changed by −0.060 (95% interval −0.249 to +0.133), F1 by +0.0028 (−0.0165 to +0.0223). Versus labels alone, MAE changed by −0.351 (−1.275 to +0.603). Going from 12k to 38k changed MAE by −0.006 (−0.029 to +0.018). These are 10,000 paired query resamples after averaging metrics across seeds. The actual API feature suggests room to improve, but its own MAE interval versus `shift3` crosses zero. It has no test coverage and is ineligible for promotion.

The 12k student passed the existing **offset** guards. Its DL21 passage, answerability and seldev weak Briers were .14582, .03820 and .01077. The last worsened from `shift3`’s .01005. Keep the declared reference and disclose that trade-off ([dense.py L403–429](../../src/rerank/q/dense.py#L403-L429), [pilot L213–252](../../work/round2_pilot.py#L213-L252), [resampling L294–328](../../work/round2_pilot.py#L294-L328)).

## Distillation answers (§3, numbered 1–6)

1. **Target.** Average the two ten-bin probability vectors 50/50 on identical answered windows. Minimize soft cross-entropy, equivalent up to a constant to forward KL. The qtrain capped means correlate at .902 and differ by .81 on average. Multiplication risks excessive confidence. Bin 9 absorbs every count ≥9. Use the sum of the nine tail probabilities for the capped expectation and derive window P(any) as 1 − P(0). Separate API answers differ from this identity by .041 for Jev and .099 for Gemini on average. Keep those for diagnostics ([pilot L36–62](../../work/round2_pilot.py#L36-L62)).

2. **Domain shift.** Freeze the distilled student. Fit one coefficient on DL22/23 human outcomes. Avoid a second full fine-tune selected on 53 queries. With the *same cap and window*, DL22/23 judged means are 5.21/4.79, Jev 5.75/5.92 and Gemini 3.95/4.16. Only Gemini undercounts on both. Training pools retain known positives and sample distractors, whereas DL uses the natural score prefix ([splits.py L174–198](../../src/rerank/data/splits.py#L174-L198), [llmteach.py L35–45](../../src/rerank/q/llmteach.py#L35-L45)). A single density multiplier cannot separate those effects.

3. **Use (b), a count prior.** For each query, let S be the student’s capped expectation and R the reference’s capped expectation on those exact IDs, computed with the [absorbing count distribution](../../src/rerank/q/dense.py#L189-L202). Add `w × [log1p(S) − log1p(R)]` to every valid `shift3` logit. Fit w from zero on the three human losses, weighting years equally, plus 0.001w². Zero recovers the reference. Recompute uncapped count, P(any) and [expected-F1 cutoff 0–10](../../src/rerank/q/dense.py#L205-L229) over the full pool in raw rank order. A count of relevant passages does not specify their ranks.

4. **Controls.** Compare each student against the identical model trained on one-hot capped observed counts, plus the no-student reference. Match pools, updates, batches, seeds and downstream fitting. Include shuffled distributions to test whether query pairing matters. G1 versus G2 at equal data tests representation. For U2, independently compare teacher and label warm starts with an identical dense-only start and human fine-tune. A frozen student with a fitted prior answers a different question from U2.

5. **Statistics.** Use seeds 13, 14, 15. Keep the three U1 teacher-versus-twin MAE tests in their own Holm family. For the new student family, register G2 versus labels and G2 versus `shift3`. Add G1 versus its labels and G1 versus G2 only if committing to those runs before test access. Keep G0, shuffling, scale, F1 and ensembles descriptive. Average each query’s metric across matched seeds, apply [paired sign flips and Holm](../../src/rerank/q/report.py#L122-L139), and bootstrap queries within test year. Show both years and seed spread. No claims of API agreement on DL19/20.

6. **Leakage.** Disclose possible prior exposure. The [Ettin reranker training data](https://huggingface.co/datasets/cross-encoder/ettin-reranker-v1-data) include 2.5M MS MARCO and 32.2M reranking pairs from MS MARCO. That establishes dataset reuse, without identifying exactly which queries the model saw. The [local audit](../../work/round2_pilot.py#L131-L159) found zero ID or normalized-text matches to DL21–23 or seldev and one text match to calib. Exclude that training row across arms. Rerunning G0 without it gave 8.730 MAE at 12k. Group by normalized query for any internal split. Verify the [held-out exclusions](../../src/rerank/data/splits.py#L91-L117) against the final manifest without opening test outcomes.

## Recipe for each run you recommend (§5.4)

- **G0, completed on CPU.** Concatenate 32 training-standardized raw scores in prompt order with 32 validity bits. Train a 64-unit GELU layer and ten-way softmax, 4,810 parameters. Use AdamW at 0.001, decay 0.01, 64 pools per batch, 1,000 updates at either size, three seeds. This holds updates fixed, roughly 5.34 versus 1.67 passes in samples drawn ([pilot L186–210](../../work/round2_pilot.py#L186-L210)).
- **G2, next on CPU.** Use the 11,991 paired qtrain pools after exclusion. Project each frozen Ettin-400m vector plus standardized score to 64 dimensions. Apply one four-head self-attention block with a 256-unit feed-forward layer, padding mask, masked mean, valid length and ten logits. This is a small adaptation of [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html) to test interactions among passages. Use G0’s loss, optimizer, schedule, controls, seeds and prior. Stream batches from [memory-mapped vectors](../../src/rerank/q/store.py#L44-L59). [Dense Split](../../src/rerank/q/dense.py#L58-L77) copies the whole split to float32. The [existing head](../../src/rerank/q/dense.py#L119-L148) needs a new pooled output for this experiment.
- **U1, protect this run.** Use the planned 512×3 head, teacher weight 0.5, mean squared tail error on the saved window, human losses on the full pool, AdamW at 0.0001, eight queries, steps 0/100/300/500 and the same three seeds ([dense.py L46–51](../../src/rerank/q/dense.py#L46-L51), [L314–360](../../src/rerank/q/dense.py#L314-L360)).
- **Conditional G1, one private A100 inference pass.** Freeze [Ettin-150m](https://huggingface.co/cross-encoder/ettin-reranker-150m-v1), bypass its scalar classifier and encode the [numbered API input](../../src/rerank/q/apiteach.py#L117-L122) with the original 1,200-character limit per passage. Bucket by length up to 5,120 tokens, BF16, start with two pools per batch. Check all splits for overflow. Cache one mean final-layer vector per passage span using token offsets, then swap these vectors into G2 with everything else fixed. All training happens on CPU. This tests a different representation, including a different encoder size. Keep text and caches private.

## CPU pre-checks and stop rules (§5.5–5.6)

**Measured.** The [length audit](../../work/round2_lengths.py#L10-L68) found 31.51M tokens for 11,992 paired qtrain pools and 101.03M for all 38,387. Median 2,606, p95 3,187, max 4,868. A 4,096 cap would truncate 253 inputs. I verified ordered passage IDs and masks, including seven short pools ([pilot L77–97](../../work/round2_pilot.py#L77-L97)). On the first 32 training pools, G0 reduced mean forward KL from 1.348 to .0057 in 1,000 full-batch updates with seed 13. Repeat that test for G2, check padding invariance and verify that zero prior weight exactly reproduces the reference.

**Cost check.** One epoch × three seeds × teacher and label arms is **606M** unpadded training tokens for the proposed 38k fine-tune. The table assumes 20k useful tokens/s on A100 or 40k on H100, excluding setup and evaluation. These speeds are guesses. The [published speed test](https://huggingface.co/cross-encoder/ettin-reranker-150m-v1#speed) uses short pairs for inference. Six fits need 14k tokens/s to finish training in 12 hours. Caching once avoids repeating encoder work across controls.

**My stop rules.** Start the frozen pass only after G2 works end to end and the main evaluation is secure. Time 200 representative pools plus the longest input. Stop if a single pool cannot fit, spans are dropped, values are nonfinite, or projected extraction exceeds two paid hours including setup. Recheck at halfway and reserve at least six hours for CPU evaluation. Debug a failed tiny-batch test before proceeding. In a pilot, stop the distillation arm if its teacher KL on a preassigned qtrain holdout still exceeds the training-mean baseline halfway through. Refit completed arms on the same full training sample. Keep seldev teacher answers diagnostic only.

Promote only on strictly lower DL21 MAE than the eligible baseline and matched control, with all three offset guards. Require G2 to improve on G0 and G1 to improve on G2. Freeze choices before DL19/20. Report completed seeds, coverage, throughput, cost, failure reason and paired validation results. Distinguish an interrupted run from a completed negative result. If imitation improves alone, claim only that.

## Problems we did not see

1. **Two training queries change the baseline.** At v2 `shift3`, the [answer BCE clamp](../../src/rerank/q/dense.py#L160-L173) cuts gradients for 2 of 12 DL23 zero-positive pools. With L = log P(none), use −L for empty pools and `−log(−expm1(L))` otherwise. My [sensitivity run](../../work/round2_pilot.py#L162-L183) moved the shift from +2.173 to +1.872 and MAE from 8.787 to 8.964. Passage Brier rose to .15014, over the .14944 guard. G0 at 12k still passed at .14912 and 8.928 MAE. Choose the loss on numerical grounds, rerun all affected rows and version the [snapshot cache](../../src/rerank/q/dense.py#L413-L418).
2. **The mean ablation still compares different quantities.** Replace the unrestricted student window sum with `tail(count_pmf(o["p"] * win)).sum(1)` to match the teacher’s capped mean ([dense.py L178–185](../../src/rerank/q/dense.py#L178-L185)). Keep the human loss uncapped.
3. **Scale and coverage are confounded.** Paired extras by sorted qtrain58 file quartile were 11,480 / 11,488 / 3,427 / 0. Report this as adding the available extras. For a size-only comparison, draw nested random subsets from the same paired population. [Stack construction skips qtrain58](../../src/rerank/q/stack.py#L26-L31).
4. **G3 cannot enter the API row directly.** [Laya outputs per-pair answers and grades](../../src/rerank/q/teachers.py#L112-L159). The [dense loader](../../src/rerank/q/dense.py#L83-L115) needs window distributions. A separate comparator could aggregate binary probabilities over 6,752 matched pairs under independence, exposing only the count distribution to training. Call it an independence-based estimate. Laya never saw the joint pool.
5. **Pretraining changes step zero.** [Selection](../../src/rerank/q/dense.py#L419-L430) assumes a valid starting checkpoint. A warm start can fail every guard and leave `min(good)` empty. Retain an explicit eligible fallback. Also average each seed’s abstention indicator before summarizing. Testing whether mean k equals zero counts only unanimous abstentions ([dense.py L232–235](../../src/rerank/q/dense.py#L232-L235), [L368–371](../../src/rerank/q/dense.py#L368-L371)).

The two scripts are local, git-ignored checks. Run from the project root with the private caches.

```sh
.venv/bin/python -B work/round2_lengths.py
.venv/bin/python -B work/round2_pilot.py
.venv/bin/python -B work/round2_pilot.py --exclude-overlap
.venv/bin/python -B work/round2_pilot.py --stable
```
