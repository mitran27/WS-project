# Review of ask.md

## Verdict

- Lead with the reversal in decision F1. At fixed ranking, the anchored head beat source-shifted Platt on sparse labels and lost on judged TREC subpools.
- Test every learned head against a global shift trained on the same losses. In my [CPU pilot](#architecture-search-and-dl21-pilot), that one change lowered DL21 count MAE from 9.39 to 8.84.
- Before the 18 Dec freeze, fix the tie rule, the sparse Brier guard and the teacher comparisons. Each can change the conclusion.
- Keep DL21 for selection, reserve DL19/20 for reporting, and spend $0 on another GPU.

## Answers to §8

1. **Use the API distributions for count decisions on the exact passages shown.** Both auxiliary training and pretraining fit rule 2. Start with the auxiliary test. The last class means *nine or more*. The current loss pulls an unrestricted student count toward a capped teacher mean, even when the teacher is certain the pool has at least nine answers ([apiteach.py L38–42](../../src/rerank/q/apiteach.py#L38-L42), [dense.py L80–96, L155–160](../../src/rerank/q/dense.py#L80-L160)).

   I joined the local Jev and Gemini `dl21.npz` windows to Ettin’s `dl21/pairs.tsv` by query and passage ID. Of 53 windows, **28 had more than nine judged positives**. The mean falls from 12.70 to 6.85 when capped. The MAE column in §5 uses the cap while the judged mean does not ([apiteach.py L166–175](../../src/rerank/q/apiteach.py#L166-L175)).

   | DL21 top 32, lower is better | MAE against min(K, 9) | Same prediction against K | Mean Brier over thresholds 1–9 |
   |---|---:|---:|---:|
   | Constant from DL22/23 | 3.28 | 9.13 | 0.215 |
   | Jev | 1.99 | 7.84 | 0.183 |
   | Gemini | 2.27 | 8.12 | 0.180 |
   | Equal probability mixture | 2.08 | 7.93 | 0.167 |

   Here K counts judged grades ≥ 2 in the saved window. The constant uses the pooled training median of 5 for MAE and training event frequencies for Brier. Scoring against uncapped K adds 5.85 MAE to every row because every prediction is at most nine. These are teacher diagnostics. Student gains still need a matched experiment.

   **Use all nine thresholds.** For each k, sum teacher mass from k through 9+. Match it with the student's probability of at least k positives on those IDs, averaging the nine squared differences. Compute student probabilities by accumulating independent Bernoulli counts with an absorbing 9+ bin. Keep the human count loss uncapped. This preserves the useful upper tail without inventing its mean. Keep the existing mean loss as the ablation. Use aggregate targets only and let human labels supervise passage relevance. The count distribution already supplies P(any) at k = 1.

   **Skip density rescaling.** Sparse judgments cannot distinguish missed positives from teacher overcounting. The 12k pools also retain positives and sample distractors ([splits.py L174–197](../../src/rerank/data/splits.py#L174-L197)). Compare a 12k teacher warm start with a labels-only warm start on identical pools, updates and seeds, then give both identical human fine-tuning. Include the dense-only start. Keep the updated §5 split separation. I verified only 3 of 12,000 shared queries have identical passage sets.

2. **Keep DL22/23 for training and DL21 for selection this week.** In the cached top 100, DL21 averages 16.58 judged positives versus 7.84 and 6.89 in training. Only 2 of 53 DL21 pools have none. A three-fold check could expose year sensitivity, but refitting on all three years would leave no independent validation year for the refit. Keep the current split and bootstrap the 53 validation queries to show how often the chosen checkpoint changes.

   Freeze the corrected guards below, checkpoints and tie-breaks. Require strictly lower validation count MAE than the reference to promote a head, and an improvement over its teacher-free counterpart to promote teaching. Otherwise keep the simpler model. Apply the same rule to `scoreglm`. Keep step 500 diagnostic. Disclose the earlier relaxation to ×1.02 passage Brier and +0.005 answerability Brier ([dense.py L17–24](../../src/rerank/q/dense.py#L17-L24)).

3. **Keep the original Holm family for T1/T2.** Verify the prespecified backbone and three matched seeds. The current report averages all matching runs ([proposal.md L74](../../proposal.md#L74), [report.py L594–616](../../src/rerank/q/report.py#L594-L616)). Show all-seed results separately. T1 compares identical selected starts. T2 compares the hurdle start with the selected independent arm. Report its actual steps per seed before interpreting the difference ([plan.md L354–357, L410](../history/plan.md#L354-L410)).

   For new claims, use a **separate Holm family** for the three Stack 1 count-MAE contrasts against the same head without a teacher, one each for Jev, Gemini and their mean. Include further teacher contrasts in the family if making significance claims about them. Show paired differences and pointwise 95% intervals for the rest. Mark this work exploratory given the earlier DL inspection. Average each query’s metric across matched seeds first, then bootstrap queries within years, preserving the 43/54 mix. Report both years, pooled results and seed spread. Use two-sided paired sign flips ([report.py L122–139](../../src/rerank/q/report.py#L122-L139)). Query intervals alone omit seed instability.

4. **The headline overstates transfer.** On the old judged subpools, the other-year offset adds only **+0.021/+0.026 F1** over the stronger source-shifted Platt baseline. The much bigger gain uses a different starting point ([nextplan.md L8–23](../history/nextplan.md#L8-L23)). Treat that fit and the hindsight count shifts as historical diagnostics. Compare source-shifted Platt, plain Platt, DL22/23 offset and heads on identical pools under one policy. Label density is a plausible explanation. Collection and retrieval also change ([trecdl.py L1–11](../../src/rerank/data/trecdl.py#L1-L11)). Claim better cutoffs only if realized F1 improves.

5. **Close the proposal with a compact evidence table.** Preserve the original Laya and LoRA rows, hurdle controls, teacher continuation, RLCD versus deterministic continuation, seeds and selected steps. Document the change to decision-only teachers and the actual grade supervision ([proposal.md L8–14](../../proposal.md#L8-L14), [L42–62](../../proposal.md#L42-L62)). Keep the ranking and cost panel, Recall@100 and corpus coverage, official FreshStack metrics, and BEIR, BRIGHT and NevIR summaries. Show fixed ten, the calib threshold and expected F1, reliability with bin counts, risk at matched coverage against max passage probability, and eligible zero/positive pool counts. Include one successful abstention and one miss using IDs and numbers only. Archive the manifest and rebuild command ([proposal.md L64–90](../../proposal.md#L64-L90), [L103–110](../../proposal.md#L103-L110)).

6. **Cut step 3’s 58k expansion first**, then its 12k warm start, then step 4’s repeated sweeps and Stack 2, then step 2’s secondary backbones. Stack construction explicitly skips 58k ([stack.py L26–31](../../src/rerank/q/stack.py#L26-L31)). Protect one complete Stack 1 comparison and one set of proposal robustness checks. Record unfinished arms as untested and promote none of them.

7. **No Shadeform run.** The remaining uncertainty is whether the same queries benefit from the head. Another backbone would add comparisons without fixing the evaluation. Use the existing CPU caches and retain the paid credit.

### Architecture search and DL21 pilot

**The most promising small addition is a separate cutoff head.** Let the calibrated probabilities estimate relevance, answerability and count. Let the new head adjust the value of returning each prefix. This tests whether a better decision rule can help even when passage probabilities stay fixed.

1. Fit one shared logit shift on DL22/23 with the heads’ three human losses. This changes the offset from +2.514 to +2.029. The ranking stays fixed.
2. Compute exact expected F1 for each prefix, including abstention. Add one learned bias per length, then choose the highest adjusted value. Each query supplies its own utility curve. The 11 biases are shared across queries.
3. Train the biases by cross-entropy against `softmax(realized F1 / 0.1)` over lengths 0–10. This adapts [AttnCut’s reward distribution, equations 4–6](https://arxiv.org/pdf/2102.12793#page=4). The small head and the abstention action are my adaptations. [Choppy](https://arxiv.org/abs/2004.13012) also learns where to cut from scores. Keeping the cutoff loss separate makes its contribution measurable.

**What I tested.** I used cached Ettin-400m scores, source Platt on calib, 158 DL22/23 training queries with equal year weights, and 53 DL21 validation queries. All rows use the same full top 100, raw score and passage-ID order, and grade ≥ 2 proxy counts. I used the corrected seldev guard described below. No test-year data, teachers, vectors or GPUs entered this pilot. These are deterministic, exploratory comparisons. The dispersion, two-parameter calibration and cutoff rows were follow-ups after looking at validation.

| Model | DL21 count MAE ↓ | Passage Brier ↓ | Answerability Brier ↓ | seldev Brier ↓ | DL21 F1 ↑ |
|---|---:|---:|---:|---:|---:|
| Fixed top ten | — | — | — | — | 0.4448 |
| Original passage-loss offset | 9.39 | 0.14651 | 0.03873 | 0.01239 | 0.4605 |
| **Shared shift with all three losses** | **8.84** | 0.14772 | 0.04067 | 0.00926 | 0.4525 |
| **Same shift + 11 cutoff biases** | **8.84** | 0.14772 | 0.04067 | 0.00926 | **0.4662** |
| Same shift + biases and three prefix features | 8.84 | 0.14772 | 0.04067 | 0.00926 | 0.4597 |
| Positive scale and shift, passage loss | 8.85 | 0.14956 | 0.03786 | 0.01074 | 0.4662 |
| Top-32 score dispersion | 9.62 | 0.16164 | 0.03817 | 0.01295 | 0.4590 |
| Four score statistics | 10.19 | 0.18338 | 0.03777 | 0.00842 | 0.4588 |
| Eight-bin histogram | 11.50 | 0.19794 | 0.07468 | 0.01074 | 0.4219 |
| Shared shift + count distribution correction | 9.68 | 0.16835 | 0.03810 | 0.00768 | 0.4596 |
| Four statistics + count distribution correction | 10.11 | 0.18167 | 0.03804 | 0.00978 | 0.4705 |
| Histogram + count distribution correction | 11.58 | 0.19817 | 0.08078 | 0.01143 | 0.4266 |

**What earned a place in the comparison?** Only the shared shift and its cutoff variants improved MAE and cleared all three guards. The shift accounts for the entire MAE change of −0.55 (paired 95% interval −1.80 to +0.68). The 11 biases added +0.0137 F1 versus that shift alone and +0.0058 versus the original offset (−0.0071 to +0.0224). Against the shift alone there was **one win, 49 ties and three losses**. The policy never abstained. Keep it as an ablation and check zero-relevant subpools before making a claim about abstention. These are pointwise validation intervals from 10,000 paired resamples. The result does not establish a transfer gain.

**Why stop here?** The best raw F1, 0.4705, came with worse MAE and passage Brier. The positive scale and shift missed the passage guard by 0.00012. Keep the guard fixed. [Zhuang et al.](https://arxiv.org/abs/2611.11480) motivate that two-parameter control with pointwise relevance scores. Their results leave the quality of pool-level count teachers open.

The alternatives borrow score dispersion from [Shtok et al.](https://research.ibm.com/publications/predicting-query-performance-by-query-drift-estimation), histogram pooling from [HistNetQ](https://arxiv.org/abs/2403.15123), and weighting sets by their size from [Tarlow et al.](https://proceedings.mlr.press/r10/tarlow12a.html). I tested simplified versions. The count correction reweights each possible total m by `exp(a × 1[m=0] + b × log(1+m))` after the shift, preserving relative probabilities among sets of the same size. Its exact prefix utilities use the joint probabilities of membership and count, following [Dembczyński et al.](https://proceedings.neurips.cc/paper/2011/hash/71ad16ad2c4d81f348082ff6c4b20768-Abstract.html).

**Local replay** uses `.venv/bin/python -B work/score_count_pilot.py`. The script lives in the ignored work folder. It checks a four-item example by enumeration, count consistency, monotonicity and agreement with the existing independent expected-F1 calculation ([pilot L89–138](../../work/score_count_pilot.py#L89-L138), [L151–186](../../work/score_count_pilot.py#L151-L186), [fitting and guards L189–274](../../work/score_count_pilot.py#L189-L274), [cutoff experiment L276–317](../../work/score_count_pilot.py#L276-L317)).

## Problems we did not list

**High**

- **The seldev guard rewards predicting one everywhere.** I counted 875 positive and 99,063 unjudged rows in the local Ettin `seldev/pairs.tsv`, with zero judged negatives. The judged-only mask gives 167 queries zero loss by construction. An all-ones predictor scores a perfect zero. Use the existing all-valid, query-macro weak-label Brier on seldev and judged-only Brier on DL. Recompute eligibility for every row, including the reference ([dense.py L75–77](../../src/rerank/q/dense.py#L75-L77), [L176–182](../../src/rerank/q/dense.py#L176-L182), [train.py L114–121](../../src/rerank/q/train.py#L114-L121)).
- **Ties change which passages get returned.** Replaying the two sorts on cached Ettin DL21 scores changed the ordered top ten on 48/53 queries and top-ten membership on **20/53**. Dense uses input order for ties. The report uses six-decimal scores then descending passage ID ([dense.py L56–62](../../src/rerank/q/dense.py#L56-L62), [decide.py L95–105](../../src/rerank/q/decide.py#L95-L105)). Use the report rule for every returned prefix and assert identical ordered IDs against the raw run. Keep the exact saved teacher IDs even where the canonical top 32 differs. Test shuffling with ties at ranks 10 and 32.
- **A named teacher row can silently test something else.** Splitting at `+` takes only the first teacher, so `att-512x3+jev+gemini` resolves to Jev. Each load also replaces the shared window mask. I verified identical API windows on DL21–23, but the files describe Ettin’s window, including for a Qwen student. Construct a single named mixture after asserting identical IDs, keep a mask per teacher, and fail on missing targets or stale snapshots. Laya and reranker files store per-pair arrays and lack the required DL22/23 count files here. Keep their matched Phase 2 comparisons separate ([dense.py L80–96](../../src/rerank/q/dense.py#L80-L96), [L325–343](../../src/rerank/q/dense.py#L325-L343), [teachers.py L157–158](../../src/rerank/q/teachers.py#L157-L158), [L176–208](../../src/rerank/q/teachers.py#L176-L208), [llmteach.py L35–45](../../src/rerank/q/llmteach.py#L35-L45)).
- **Selection and testing average different quantities.** Selection averages seed metrics. Testing averages probabilities before absolute error, Brier and cutoff, yielding an ensemble. Dense reports bootstrap intervals only. Save per-seed, per-query metrics for §8.3 and label the ensemble separately ([dense.py L344–383](../../src/rerank/q/dense.py#L344-L383)).
- **Disable the old cross-year fit before rebuilding.** The Phase 2 report automatically fits on each test year to evaluate the other ([report.py L521–527](../../src/rerank/q/report.py#L521-L527)). Exclude that path from the rule 3 run. Preserve the prior disclosure and freeze the validation choices before opening any new test tables.

**Medium**

- **Different pools and cutoff calculations.** Dense reads up to 100 rows and uses a ratio approximation. Phase 2 reads 32 and can evaluate exact expected F1. Use the existing exact calculation in raw rank order, without sorting corrected probabilities ([dense.py L56–62](../../src/rerank/q/dense.py#L56-L62), [L164–189](../../src/rerank/q/dense.py#L164-L189), [train.py L58–77](../../src/rerank/q/train.py#L58-L77), [decision.py L34–48](../../src/rerank/decision.py#L34-L48)). Only 52.6%, 50.0% and 36.7% of cached DL21/22/23 top-100 rows are judged. Label full-pool count and F1 as qrel proxies. Rerun on judged subpools for a separate check.
- **The comparisons need narrower names.** The offset minimizes passage BCE alone. Add a scalar shift optimized with the same human losses as the heads to isolate the value of query variation. Compare attention with the pooled FFN and publish parameter counts. The FFN differs in capacity, and `nocount` removes the explicit shift while retaining count loss ([dense.py L103–129](../../src/rerank/q/dense.py#L103-L129), [L209–224](../../src/rerank/q/dense.py#L209-L224), [L250–284](../../src/rerank/q/dense.py#L250-L284)).
- **Step 4 covers Phase 2.** The apply command loads saved `QHead` weights. Dense saves prediction snapshots. Save the selected dense weights and ordered IDs for its own shuffle and subpool checks. Step 3 also needs a new training path because dense currently initializes a fresh head and samples only DL22/23 ([apply.py L45–60](../../src/rerank/q/apply.py#L45-L60), [dense.py L45–46](../../src/rerank/q/dense.py#L45-L46), [L250–269](../../src/rerank/q/dense.py#L250-L269), [L337–343](../../src/rerank/q/dense.py#L337-L343)).

**Low**

- **Clarify the diagram.** The anchor is an independent arm. Its answerability comes from the product of empty probabilities. Only the hurdle uses the learned set logit. Describe Q0 as “no explicit query adapter” since pair vectors already encode the query ([head.py L59–62](../../src/rerank/q/head.py#L59-L62), [decide.py L77–84](../../src/rerank/q/decide.py#L77-L84)).

## Suggested changes to §6 plan

Hours are my estimates for hands-on work, excluding queue and training time. The order is the priority if the freeze is close.

| Step | Change | Cost in hours | Expected effect |
|---|---|---:|---|
| 1 | Keep the completed caches separate. Record window hashes, refusals and capped metrics. | 0.25 | Reproducible coverage with no more calls |
| 2 | Fix ties, guards, seed aggregation and teacher loading. Disable cross-year fitting. Version snapshot paths. | 1.5–2.5 | Valid comparisons and a replayable selection record |
| 2 | Run Stack 1 controls and API arms first. Log selected steps, signed count error, MAE, both Briers and realized F1. | 1–2 | Separates calibration, attention and teaching |
| 4 | Prioritize shuffle, depth 20/50/100, BM25 versus dense and existing transfer evidence. | 0.5–1 | Covers proposed robustness checks |
| 3 | Run the paired 12k test after the core comparisons. Defer 58k first under time pressure. | 1–2 | Isolates the effect of pretraining |
| 5–8 | Freeze one manifest, record Q0–Q3 and rejected rows, then rebuild plots, tables and slides from it. | 1–2 for checks | Prevents mixing older and final results |

## Report framing

1. **What did cross-encoding buy?** With the same ModernBERT base and training data, dev MRR@10 rose from 0.510 to 0.599. Reranking 100 candidates took 541.7 ms versus 17.9 ms for the bi-encoder with stored vectors ([controlled study L5–18](../../baseline/comparisons/05-trained-bi-vs-cross/RESULTS.md#L5-L18), [timings L5–22](../../baseline/comparisons/06-efficiency/RESULTS.md#L5-L22)).
2. **The decision gain reversed across datasets.** At fixed Ettin ranking, Stack 1’s anchored ensemble moved seldev proxy F1 from 0.537 to 0.600. On judged DL19/20 subpools it moved from 0.445/0.529 to 0.395/0.484. Show the reliability plot and a missed cutoff beside this result ([plan.md L375–393](../history/plan.md#L375-L393)).
3. **What did the original architecture tests establish?** Show T1’s zero difference and T2 beside their selected steps. Explain how often validation retained the initial model. Put the inconsistent query-adapter effect in the ablation table ([ask.md L87–92](ask.md#L87-L92)).
4. **What survives a fair calibration baseline?** End with the new paired changes from global offset to score-only model, pooled FFN and attention, then teacher versus the identical untaught head. Report count MAE and F1 side by side. If validation keeps step zero, say “No learned correction cleared our validation criteria.” If MAE alone improves, claim better count estimation. The new dense tables were unavailable locally at review time.
