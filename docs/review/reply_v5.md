> Review of the paper and GPU plan, written by another agent on 18 Dec 2026 against the `final` branch layout (its links point to paths on `final`, e.g. `src/decisionranker/...`, `paper/results/...`). Acted on: the six corrections, the return-length table, the always-answerable Brier, the Part I recipe wording, and a cross-year count-loss study (see `paper/results/tables/crossyear.md` on `final`).

# DecisionRanker paper review and GPU plan

**For the new search model, start with [the proposed architecture](#proposed-architecture) and [GPU schedule](#gpu-plan-and-stopping-rules).** Keep the offset calibration fixed, learn human relevance grades for ranking, and use Jev and Gemini only for deciding how many results to show. The first 18 fits can use existing features. The most useful extra GPU work is encoding additional human-judged passages.

**For the current paper, I would run six matched ModernBERT fits and add a table showing whether choosing how many results to return beats always returning ten.** These address the course question and the paper’s title directly. For lower count error, I would test one change to the training loss on the existing frozen Ettin features.

## What the results support

The most useful link between the two parts is that a model can rank well and still give poor advice about when to stop. Ettin led the [backbone screen](paper/main.tex#L226-L241) at 0.670 MRR@10. With sparse-label calibration, its mean count error on DL19/20 was 14.39. A single offset fitted on DL22/23 brought that down to 8.79. The selected 51.4M-parameter head reached 9.05.

| Existing result | Offset | DecisionRanker | What to show |
|---|---:|---:|---|
| DL21 selection MAE ↓ | 9.393 | **8.583** | Why the head was selected |
| DL19 MAE ↓ | **12.257** | 13.008 | The head undercounted by 10.31 passages on average, offset by 7.76 |
| DL20 MAE ↓ | 6.031 | **5.906** | Smaller absolute errors and a reversal in the point estimate |
| DL19/20 F1 ↑ | **0.507** | 0.499 | The cutoff advantage remains uncertain |
| DL19/20 mean results returned | 8.38 | 7.96 | The head returned 0.42 fewer passages per query |

Sources are the [selection table](paper/main.tex#L379-L395), [offset results](paper/results/locked_test/locked_results.json#L36-L68) and [head results](paper/results/locked_test/locked_results.json#L366-L398). The last row gives a reason to plot F1 against average list length. A shorter list could be useful even when F1 is similar. The study did not measure user satisfaction.

**Suggested replacement for the abstract’s closing results**

> In an exploratory analysis of 97 DL19/20 queries, a single calibration offset fitted on DL22/23 reduced mean absolute count error from 14.39 to 8.79. The candidate-aware head selected on DL21 reached 9.05, a difference of +0.26 passages per query relative to the offset (95% CI −0.38 to +0.90). Its mean return length was 7.96 versus 8.38, with F1 of 0.499 versus 0.507. Distilling Jev and Gemini counts reduced a small student’s error by 1.46 passages relative to the same student trained on human counts, but the offset retained the lowest observed error.

The [paired intervals](paper/results/locked_test/locked_results.md#L21-L24) allow both gain and harm. Replace “as good as” and “matches” with “we detected no improvement.” Replace “tested once” with “one locked reporting pass after partial test exposure,” consistent with the [manifest](paper/results/locked_test/manifest.json#L1-L20) and [disclosure](paper/main.tex#L345). Preserve that analysis. All proposed experiments below are separate development studies. Leave DL19/20 closed.

## The missing decision experiment

**Add a Phase 2 table on the same unfiltered top-100 pools.** Compare always returning 10, the best constant length from 0–10 fitted on training queries, offset with expected F1, DecisionRanker with expected F1, and the best prefix per query in hindsight. The last row is an upper bound. Report realized F1, paired change from fixed 10, mean length, percentage at 10, false abstentions and missed empty pools. Plot the fixed-length curve and put the two adaptive policies on it.

Use the two cross-year folds below and the [existing fixed and oracle logic](src/decisionranker/core/report.py#L222-L240) with the [Phase 2 masks and prefix order](src/decisionranker/heads/dense.py#L55-L80). Keep every query, including those with zero judged positives. The [ranking evaluator](src/decisionranker/eval/metrics.py#L58-L65) skips queries without relevant judgments, so use the [decision evaluator](src/decisionranker/heads/dense.py#L211-L230) here. The [Phase 1 top-ten column](paper/results/tables/phase1.md#L144-L149) uses fully judged subpools. Copying those values into Phase 2 changes the comparison.

Describe the optimizer as exact over **frozen-rank prefixes of length 0–10 under conditional independence**. The [application](src/decisionranker/model.py#L143-L158) passes probabilities in raw-score order, which need not sort them by probability.

**Add a simple check on abstention.** The [density table](paper/main.tex#L69-L82) reports only two pools with zero judged positives among 97. Always assigning answerability probability 1 therefore scores **2/97 = 0.0206** on answerability Brier, slightly lower than the head’s 0.0220 and offset’s 0.0229. This is arithmetic from the reported counts. It says little about identifying empty pools. Give the actual error counts by seed and evaluate separately on matched positive-removed and positive-retained development pools. Label those as synthetic stress tests.

## GPU work in priority order

### 1. Isolate the training differences in Part I

The [caption and conclusion](paper/main.tex#L152-L177) attribute the gap to architecture alone. The [recipes](src/baseline/train.py#L41-L62), [training loop](src/baseline/train.py#L196-L236) and [losses](src/baseline/train.py#L256-L302) show a substantial difference in supervision.

| Default recipe | Query draws over the full schedule | Negatives | Validation queries × depth |
|---|---:|---|---:|
| ModernBERT bi | 64,000 | 3 hard plus in-batch | 200 × 100 |
| ModernBERT cross | 8,000 | Up to 15 in the group | 200 × 100 |
| Qwen3 bi | 16,000 | 3 hard plus in-batch | 100 × 50 |
| Qwen3 cross | 2,000 | Up to 7 in the group | 100 × 50 |

These are draws, including repeats. Verify any overrides in the run logs. The three ModernBERT seeds all favor the cross-encoder, with a [mean gap of +0.078 MRR@10](paper/results/part1/REPORT.md#L426-L431). Call this a **same-backbone comparison under different training recipes**.

**Proposed matched rerun on Shadeform H100.** For each seed 13–15, save a shared sequence of 2,000 batches of eight queries. Use one positive and the same seven BM25 negatives per query for both models, identical passage spans, the same within-group softmax loss, optimizer schedule, validation set and checkpoint rule. Disable extra in-batch negatives for this control. Keep the original recipes as a practical comparison. Measure dev MRR@10, BEIR-five nDCG@10 and FreshStack α-nDCG@10, plus tokens and GPU minutes. This tests whether the in-domain gain and transfer reversal survive matched supervision. It requires a training-code change.

### 2. Target count error and test the label-density explanation

**Use Modal L40S workers by seed with cached features.** Train on DL22 and evaluate on DL23, then reverse. Refit calibration in each training fold. The [current preparation](src/decisionranker/pipeline/prepare.py#L42-L45) and [worker](src/decisionranker/pipeline/worker.py#L153-L166) combine the years. Splitting their outputs afterward would leak information. Keep DL21 as previously used development data.

Run four conditions per direction and seed, **24 adaptations**. Restart each from the same qtrain-pretrained state for its seed. The [worker saves `_state_pre`](src/decisionranker/pipeline/worker.py#L111-L119). Keep frozen Ettin, the 1024×4 head, 100 adaptation updates, the original unfreezing schedule and the same batches. Export predictions for the held-out year explicitly. The [current dense prediction loop](src/decisionranker/pipeline/worker.py#L76-L95) only exports DL21 and seldev.

| Training judgments | Original squared log-count loss | Absolute count loss |
|---|---|---|
| All available judgments | Reproduction control | Primary accuracy candidate |
| Retain one random positive per positive pool | Density control | Check whether the loss effect depends on density |

For the sparse condition, hide the remaining positives from all training targets and refit the offset with the same mask. Preserve judged negatives and every candidate. Evaluate on all available held-out judgments. This isolates the effect of removing positive labels within the same pools. It only approximates MS MARCO supervision.

The [current objective](src/decisionranker/pipeline/worker.py#L42-L49) compresses large count errors with a logarithm. My hypothesis is that using `abs(sum(p) − K) / 10` will reduce undercounting on high-count queries. The divisor is a proposed fixed scale. Keep passage and answerability losses unchanged. Compare with offset, a positive-slope two-parameter logistic recalibration and the original head. Report signed error by count range, MAE, F1, paired query intervals and all [three calibration limits](src/decisionranker/pipeline/protocol.md#L3) relative to the fold’s offset. Advance the new loss only if it improves MAE over the original head and simple baselines in both directions, clears the limits and preserves F1. Confirm any gain on fresh queries.

**Why this matters.** Only 3,797/7,600 DL22 slots and 3,009/8,200 DL23 slots are judged, versus [6,543/9,700 DL19/20 slots](paper/results/model/calibration.json#L393-L399). The training counts come from [local pool statistics](work/trecdl/stats.json) produced by [the data builder](src/decisionranker/data/trecdl.py#L185-L198). Include those counts in the paper. Passage Brier uses judged pairs while [count MAE and F1](src/decisionranker/heads/dense.py#L211-L230) treat unjudged passages as negative. Show a judged-only sensitivity analysis. [NIST DL22](https://trec.nist.gov/data/deep2022.html) and [DL23](https://trec.nist.gov/data/deep2023.html) also propagate labels to near-duplicates. Report how often a pool contains multiple members of one class. Correlated labels matter for answerability and expected F1. The expected count remains the sum of marginal probabilities even with dependence.

### 3. Use Jev and Gemini for cutoff decisions

The [teacher-trained G2 student](paper/results/locked_test/locked_results.md#L34-L41) beat its label-trained twin on MAE. Its F1 difference was +0.021 with an interval of −0.011 to +0.049. G0 and G2 differed by only 0.001 MAE. Start with the cheaper score-only G0.

If the oracle curve shows room to improve, train a small cutoff model inspired by [Choppy](https://research.google/pubs/choppy-cut-transformers-for-ranked-list-truncation/). Feed it the frozen raw-score sequence and predict realized F1 for each of the 11 possible lengths, trained on human judgments. Compare scores alone against scores plus the frozen G0 Jev–Gemini count distribution. Include label-trained and shuffled G0 controls. Keep the [teacher window](src/decisionranker/students/student.py#L104-L132) at exactly 32 passage IDs, with the 9+ bin. This changes only the return policy. Count MAE and passage probabilities stay fixed. Claim a cutoff gain only if it beats the strongest fixed length and the existing policy across both development years. No new API calls are needed.

**Spending plan.** With the previously stated credits, I would initially cap Shadeform at $25 and Modal at $10. Time 100 updates and one validation pass per architecture before committing to all seeds. These proposed limits leave room for overhead. Prioritize a complete matched pair over partial runs across more backbones. I would postpone a wider head, another teacher sweep and the earlier checkpoint blend. The locked results now make cross-year performance the more useful question.

## Corrections before submission

1. **Correct the data split.** [Section 3](paper/main.tex#L63) places `calib` in dev. The [split builder](src/decisionranker/data/splits.py#L121-L141) draws it from MS MARCO training queries. Only `seldev` comes from dev among those two splits. Document the [11,991 eligible pretraining pools](src/decisionranker/pipeline/prepare.py#L35-L41), the overlap exclusion and the difference between sampled 32-passage pools and natural top-100 pools.
2. **Fix the table and figure labels.** In the [locked table](paper/main.tex#L298-L307), 0.508 exceeds the bold 0.507 for F1. The [transfer plot](src/baseline/deliver/figures.py#L40-L45) uses the course subset on its x-axis, while the referenced table shows the full collection. Label the subset explicitly. Move the reliability legend above its panel so the Platt line remains visible.
3. **Name the models in each comparison.** The [DL20 interval](paper/results/part1/REPORT.md#L283-L290) compares MiniLM-L12 to E5-base. The pooled result compares it to BGE-base. [Part I selects winners before bootstrapping](src/baseline/report.py#L186-L202). Describe these as exploratory best-per-collection comparisons. Use a fixed pair for inferential claims.
4. **Distinguish model versions.** The [ECE code](src/decisionranker/model.py#L388-L403) pools seed-passage predictions. Report 0.091 for that calculation, 0.080 for the shipped seed 13 and 0.067 for offset. The locked MAE and F1 average per-query metrics across seeds. The [protocol](src/decisionranker/pipeline/protocol.md#L7) specified 500 heavy pretraining updates. Document the change to 750 in [the actual run](paper/main.tex#L280-L284).
5. **Repair Appendix B before claiming clean reproduction.** The [entry point](train.py#L37-L46) omits Qwen3-bi from the default encoder run. Its teacher command requests `qtrain58` while [preparation](src/decisionranker/pipeline/prepare.py#L20-L41) requires `qtrain.npz`. Document how to supply the exact cached teacher windows and distinguish paid recollection from local replay.
6. **Unify the checkpoint paths.** The [worker](src/decisionranker/pipeline/worker.py#L153-L174) defaults to `outputs`, the [validator](src/decisionranker/pipeline/score_gpu.py#L14-L16) expects `outputs_h100` and [all grid arms](src/decisionranker/pipeline/score_gpu.py#L37-L52), and the [model builder](src/decisionranker/model.py#L255-L265) reads `replay_h100`. Give the three stages one shared run directory and add a validation option for the default labels-only training command. Separate the historical [manifest check](src/decisionranker/pipeline/locked_test.py#L1-L20) from the clean-build instructions.

## A decision model for web search

**I would build a local model that answers three questions from the same search results.** How useful is each passage? Does this pool contain an answer? How many results should we show? [TypeSafe’s Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) and [Google’s Decisions API](https://aistudio.google.com/docs/decisions-api) illustrate the interface. This proposal uses our existing models. No provider calls are needed at inference.

### What the research changes

- **Calibrate first.** [Zhuang et al., Beyond Ranking, §5–6](https://arxiv.org/abs/2611.11480) evaluated Jev with TREC judgments, fitted a two-parameter calibration and used the probabilities to choose a cutoff. Their Jev scores were overconfident before calibration. Add this preprint to related work. Their cutoff uses a ratio of expected counts on judged documents. We can directly test whether integrating over the uncertainty in those counts changes the decision.
- **Test grades in shared context.** [BlitzRank++](https://arxiv.org/abs/2612.22833) found graded scoring stronger than yes/no and setwise choice at matched window sizes in its decision-model experiments. [Dinzinger et al.](https://arxiv.org/abs/2610.32318) found specialist rerankers stronger in their comparisons through 9B parameters. These studies support testing a graded head against a strong reranker. They do not establish that a general decision model will improve this system.
- **Keep ranking and calibration measurable separately.** A score shift can change every probability without moving a single result. [Scale Calibration of Deep Ranking Models](https://research.google/pubs/scale-calibration-of-deep-ranking-models/) discusses this issue. Here the [two-backbone FFN](paper/results/tables/learned_ranking.md#L7-L15) gained 0.0107 nDCG@10 over Ettin. Against fixed fusion its gain was 0.0067 with a 95% interval of −0.0019 to +0.0153. The value of the learned head beyond simply adding BGE is still uncertain.

### Proposed architecture

```mermaid
flowchart TD
    Q["Query + BM25 top 100"] --> E["Frozen Ettin"]
    Q --> B["Frozen BGE-M3 · research variant"]
    E --> P["Calibrated probability of grade 2 or 3"]
    E --> H["Passage features + pooled context"]
    B --> H
    H --> G["Human-trained grade split within each class"]
    P --> G
    G --> R["Expected grade · experimental order"]
    E --> V["Raw Ettin order · paper default"]
    E --> S["Local student on Ettin's 32-passage window"]
    T["Cached Jev + Gemini decisions"] -. training only .-> S
    P --> D["Answerability and expected count over all 100"]
    D --> K["Evaluate return lengths 0–10"]
    S -. optional adjustment .-> K
    V --> K
    R -. separate experiment .-> K
    K --> O["Return the chosen prefix or abstain"]
```

### First experiment with the cached features

**Freeze the probability of relevance, then learn which relevant passages are excellent.** Start with the [offset](src/decisionranker/heads/dense.py#L247-L262) fitted on the training year. Also fit a positive-slope logistic calibration of raw Ettin scores on that year as a separate baseline. Give both the same query weighting. Fix the offset as the primary anchor so the grade experiment changes only the ranking.

Let `p` be the frozen probability of grade 2 or 3. Reuse the [384-wide pooled FFN](src/decisionranker/heads/drank.py#L90-L114) and the [two conditional outputs from Phase 1](src/decisionranker/heads/head.py#L109-L114). Learn `d = P(grade 1 | grade < 2)` and `e = P(grade 3 | grade ≥ 2)` from human judgments.

```text
P(grade 0, 1, 2, 3) = [(1−p)(1−d), (1−p)d, p(1−e), pe]
expected grade     = (1−p)d + p(2+e)
```

This gives a useful guarantee on the same 100 candidates. Expected grade lies between `2p` and `1 + 2p`. Two passages more than 0.5 apart in relevance probability cannot reverse order. Closer pairs can move. Binary Brier, answerability and count MAE remain identical to the anchor. **This arm can improve ranking and prefix F1 only.** For lower count MAE test the [separate count-loss experiment](#2-target-count-error-and-test-the-label-density-explanation). Keep the paper’s raw Ettin order unchanged.

The [existing graded variant](src/decisionranker/heads/drank.py#L202-L216) sorts mainly by expected grade while [LambdaRank trains a separate residual score](src/decisionranker/heads/drank.py#L229-L238). Compare three arms on identical frozen inputs.

| Arm | Score used for LambdaRank and sorting | Purpose |
|---|---|---|
| Residual control | Standardized fusion + learned correction | Measure the benefit of fusion and residual ranking |
| Joint four-grade head | Expected grade from four-way softmax | Test direct alignment of training and sorting |
| Conditional grade head | Expected grade from the formula above | Test whether the ranking can improve while preserving offset calibration |

Use the same 0.5 grade cross-entropy, 0.4 LambdaRank and 0.1 binary cross-entropy weights for comparison. The binary term is constant for the frozen anchor. Use only judged rows and judged pairs for the losses, keep every candidate visible and use Ettin order for exact ties. The current [ranking loss uses all valid pairs](src/decisionranker/heads/drank.py#L230-L238), so retrain the control with the same masking. Include frozen Ettin, BGE alone and training-fold global fusion without learned corrections.

### Does the cutoff computation earn its complexity?

Before training a cutoff network, compare fixed ten, the best fixed length on the training fold, a training-fold probability threshold, the plug-in approximation below, the [current exact calculation](src/decisionranker/decision.py#L34-L48) and the hindsight oracle. Use the same order and probabilities. For positive lengths, the plug-in utility is `2 × sum(p in prefix) / (k + sum(p in pool))`. Give both rules the same empty-list utility `product(1−p)` and cap at ten.

For example, with two independent probabilities 0.90 and 0.40, the plug-in rule prefers two results (0.788 vs 0.783). Exact expected F1 prefers one (0.780 vs 0.747). This is a worked example. Measure how often the rules disagree and the paired change in realized F1. Report both natural pools and fully judged subpools separately. The published Jev F1 and our locked F1 use different splits, candidate handling and cutoffs, so their difference cannot measure progress.

### What the teachers can add

I verified that both local `qtrain.npz` archives contain the [count probabilities and a separate answerability field](src/decisionranker/teachers/apiteach.py#L147-L165). The [current preparation](src/decisionranker/pipeline/prepare.py#L20-L29) reads only the count distribution. Check finite coverage and [passage-ID alignment](src/decisionranker/students/student.py#L64-L79) before training. Swapping two passages leaves a count unchanged. These responses cannot identify which passage belongs first.

Train a local [G0 student](src/decisionranker/students/student.py#L136-L143) with two outputs on the matched 32-passage windows. Use soft cross-entropy for the Jev–Gemini count mixture and binary cross-entropy for the mean of available finite `p_any` targets. Mask missing answers and check agreement with `1 − P(count = 0)`. Keep the teacher model separate from the human grade head. No provider calls at query time.

Start with the unadjusted utility for each length. Test only two fitted corrections. Let `Δcount` be student minus baseline expected capped count on the **same** 32 passages, and `Δempty` be student minus baseline empty probability there. Compute the baseline values from the passage probabilities on those IDs. For positive lengths add `a × (k/10) × Δcount` to utility. For zero add `b × Δempty × P(no relevant passage outside the window)`. This last factor limits a mistaken abstention when the rest of the pool contains strong evidence. Treat the adjusted values as action scores. Keep the reported probabilities unchanged.

Fit the two coefficients by ridge regression toward zero against realized F1 minus base utility, with equal weight per query. Use four inner query folds within each training year to supply predictions from models that excluded each target query. Repeat for no correction, count only, both outputs, label-trained and shuffled controls. Recompute the curve in the actual return order. If the teacher fails to improve the decision, leave it out of the deployed path.

### GPU plan and stopping rules

| Priority | Work | What decides the next step |
|---|---|---|
| 0 · Local | Fit fold-specific offset and two-parameter calibration. Compute the cutoff comparison above. Count incorrect top-ten pairs with a probability gap above 0.5 that the conditional head cannot reverse. | If those errors dominate, prioritize the unrestricted four-grade head. If a fixed prefix already approaches the oracle, deprioritize learning a cutoff. |
| 1 · Shadeform H100 | Run the three ranking arms, seeds 13–15, DL22 → DL23 and DL23 → DL22. **18 fits** on cached Ettin and BGE-M3 features. | Compare nDCG@10 within the same 100, judged-passage Brier and end-to-end latency including BGE. |
| 2 · Shadeform H100 | If eligible additional labels exist, pretrain the conditional head on extra judged examples and repeat its six fits. Give a top-100-only control equal updates. | Keep the added data only if it improves on that matched control in both years. |
| 3 · Modal L40S | Run the G0 teacher controls and inner folds by seed. Test the cutoff correction first in frozen Ettin order. | Require better realized F1 than the unadjusted rule and best training-fold fixed length in both directions. Report mean length, false abstentions, missed empty pools and the three calibration limits. |

**Where the extra human judgments are.** The [top-100 cache](work/trecdl/stats.json) contains 3,797 judged pairs in DL22 and 3,009 in DL23. The local `work/trecdl/dl22/qrels.tsv` and `dl23/qrels.tsv` contain 386,416 and 22,327 rows respectively. Those are expanded files. [NIST’s 2022 report, Table 4](https://trec.nist.gov/pubs/trec31/papers/Overview_deep.pdf#page=13) explains how large duplicate groups inflate those totals. [DL23 used the same propagation procedure](https://trec.nist.gov/pubs/trec32/papers/Overview_deep.pdf#page=10).

The [current data builder](src/decisionranker/data/trecdl.py#L161-L173) extracts text only for candidates and [keeps only their duplicate mappings](src/decisionranker/data/trecdl.py#L191-L198). Use the full [NIST duplicate classes](https://trec.nist.gov/data/deep2023.html) before spending GPU time. In the training year only, keep one representative per query and class, remove classes already present for that query in the top 100, and report remaining examples by query and grade. Sample queries uniformly. Cache the extra frozen pair vectors once. Use them for conditional grade pretraining only, then adapt and calibrate on natural pools. Sampling by judgment changes the count distribution. These examples add coverage within the same training queries.

**Run controls.** Fix the primary comparison to conditional grading versus training-fold global fusion. Use the [existing optimizer settings](src/decisionranker/heads/drank.py#L194-L203), batch eight, 300 updates per adaptation, no best-seed selection. Preserve all candidates for ranking positions and mask unjudged pairs separately in [LambdaRank](src/decisionranker/heads/drank.py#L117-L124). Use the same deterministic tie rule, aligned query and passage IDs, and a fresh cache per fold and arm. The [existing driver](src/decisionranker/heads/drank.py#L131-L175) loads test inputs and reuses scores by row name. Use a development-only entry point that never loads DL19/20 and fits all score normalization, fusion and calibration on the training fold. DL21 remains previously inspected development data.

**What would change my recommendation.** Average metrics over seeds per query. Show paired differences by year and a year-stratified query bootstrap. Advance a new order only if it improves on Ettin and global fusion in both directions, clears the original calibration limits and justifies its extra latency. If the residual control performs just as well, favor the simpler model. If a ranking gain hurts prefix F1, report the trade-off and retain frozen order for the decision application. For an independent check, reserve fresh queries with human judgments of all 100 candidates, including empty pools. Report a deliberately enriched empty-pool slice separately from representative traffic.

**Budget.** The proposed initial caps are $25 on Shadeform and $10 on Modal across this plan, shared with any paper-review work. Time one fit and one feature batch first. Skip extraction if rebuilding the corpus would consume the remaining budget. Scale only after the comparisons above. No improvement has been measured for these proposals.
