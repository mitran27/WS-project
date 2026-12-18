# Which experiments deserve the last 14 A100 hours?

**Reviewer recommendation · 13 December 2026 · Decisions by the evening of December 15**

Keep the **512-wide, three-block attention head** as the main candidate. Give it two things the earlier experiments lacked — dense human supervision for counts and training pools that resemble the lists it will actually see. The main comparison is the new head against **the same frozen Ettin-400M with the same calibration data**.

| Decision | Recommendation |
|---|---|
| First GPU jobs | Prepare DL21–23 features (G1) and complete the 12k Ettin pools to BM25 depth 100 (new G21). |
| First CPU comparison | Global offset, score-only count model, matched FFN and the large attention head on identical pools. |
| Main outcome | Lower count error with stable passage calibration. Claim better retrieval decisions only if realized set F1 improves too. |
| GPU plan | Up to 8.2 hours of new jobs, 3.0 for any remaining Qwen cache work, 2.8 in reserve. [See the allocation](#4-reviewers-pick). |
| Scope | Local data and frozen rerankers. No external API calls, no backbone updates and no new model selection on DL19/20. |

[Phase 2 evidence](plan.md) · [Count-preserving design](replan.md) · [Proposed larger head and label sources](nextplan.md)

**Why this order?** The [oracle study](nextplan.md#L12-L31) puts the best per-query count adjustment at 0.532 / 0.616 F1 on DL19 / DL20, compared with 0.509 / 0.560 for adjusting concentration alone. Those are hindsight ceilings. The [earlier size experiment](plan.md#L354-L367) also gave mixed results across backbones. The useful question is whether the large head learns *which queries need more results* than a global recalibration would return.

## 1. Data and rules

| Split | Queries | Query–passage pairs | Role in this review |
|---|---:|---:|---|
| qtrain | 12,000 | 383,975 | Existing sample, up to 32 candidates per query |
| Same queries in train58 | 12,000 | 1,199,584 | G21, up to 100 per query |
| qtrain58 | 58,201 | 1,862,137 | Existing volume comparison |
| calib / seldev | 1,000 / 1,000 | 100,000 / 99,938 | Source calibration / sparse validation |
| DL22 / DL23 | 76 / 82 | Up to 15,800 at depth 100, or 31,600 at the original 200 | Dense training and calibration |
| DL21 | 53 | Up to 5,300 at depth 100, or 10,600 at the original 200 | Dense validation |
| DL19 / DL20, ordinary | 43 / 54 | 4,300 / 5,400 | Final evaluation at BM25 depth 100 |
| DL19 / DL20, judged subpools | 43 / 54 | **2,835 / 3,708** | Realized F1 and count evaluation |
| DL19 + DL20 at depth 1,000 | 97 | Up to 97,000 | Original G13 proposal, outside the default run |

I checked the local training manifests and counted ordinary and judged rows separately in the saved Ettin exports. The DL21–23 figures are planning ceilings before exclusions. NIST reports [53 passage queries in 2021](https://trec.nist.gov/pubs/trec30/papers/Overview-DL.pdf), [76 in 2022](https://trec.nist.gov/pubs/trec31/papers/Overview_deep.pdf) and [82 in 2023](https://trec.nist.gov/pubs/trec32/papers/Overview_deep.pdf). That gives the count head **at most 158 distinct dense training queries**. Repeated subpools from a query share the same evidence.

### Rules for this experiment freeze

- Freeze ranking by raw reranker score and passage ID. Disable voting and diversity for the comparison. Keep all MS MARCO and DL text on team machines.
- Laya and local language models can teach answerability, count and cutoff only. Exclude a student's own rerankers from its teachers, including both components of a stack.
- Fit dense corrections on DL22–23. Select on DL21, with seldev as the sparse check. **DL19/20 are evaluation only.** The cross-year offsets in [nextplan.md](nextplan.md#L36-L45) stay historical diagnostics. Do not use either test year to fit an offset or choose a model in this run.
- Retain the original T1/T2 analyses. Call the new comparisons exploratory because earlier DL results informed this design. Freeze the chosen configuration on December 15. December 16 is for replay and packaging. The report is due December 18.

## 2. Review of all 20 experiments

The hours, value and priority are the team's original estimates for the full versions. H, M and L mean high, medium and low expected value for the report. The last column gives my recommendation for this deadline. Smaller allocations are **spending limits** and may cover only a pilot.

| ID | Experiment and dependency | A100 h | CPU job-h | Value | Original priority | Reviewer suggestion |
|---|---|---:|---:|:---:|:---:|---|
| G1 | DL21–23 features on Ettin-400M, BGE-M3 and Qwen-4B. Requires the v2 corpus on scratch. | 1.5 | 2.5 | H | 1 | **Keep.** Complete Ettin on all three years first. Check ID joins and duplicate handling before scoring more models. Build stacks on CPU. |
| G2 | G1 features for the other five rerankers | 1.5 | 0.5 | M | 5 | **Drop.** Extending validation to five more models adds no new human judgments. |
| G3 | Local Qwen 14B decision teacher on 12k pools plus calibration, selection and dense sets. Requires a working local inference engine. | 3.5 | 0.5 | H | 2 | **Cut to 0.5 h pilot + up to 1.5 h.** Ask for aggregate decisions on the exact student pool. Expand only after the quality and throughput checks in §5. |
| G4 | Local teacher on all 58k pools after a G3 gain | 9.0 | 0.5 | M | 7 | **Drop.** The 12k trial must first show that its targets improve the student. |
| G5 | Second local teacher for agreement filtering, dependent on G3 | 2.5 | 0.3 | M | 6 | **Replace with cached Laya and eligible reranker controls.** Compare on the same queries. Agreement alone does not establish accuracy. |
| G6 | Clef-flash local fallback | 4–6 | 0.3 | L | 10 | **Drop.** Cached decision targets already provide a local fallback. |
| G7 | Ettin middle and final layers on training and evaluation pools | 1.5 | 6 | M | 3 | **Keep conditionally.** Mix the three layer vectors with learned scalar weights before the same projection. Compare against final-layer-only on identical IDs and at matched width. |
| G8 | BGE-M3 passage similarity as attention bias | 1.0 | 4 | M | 4 | **Replace with a CPU test.** Use duplicate IDs and cached-vector similarities to flag repetition. A reranker pair vector includes the query, so label this a proxy for passage similarity. |
| G9 | Eight Ettin dropout passes for uncertainty | 3.5 | 4 | M | 8 | **Replace with cached seed disagreement.** Compare risk at matched coverage against score margin and expected-utility advantage. |
| G10 | Extra query-only embedding for answerability | 0.3 | 3 | L | 9 | **Drop.** First check whether a query's answerability changes when evidence is removed while its wording stays fixed. |
| G11 | ColBERTv2 or jina-colbert-v2 late interaction on all splits | 2.0 | 6 | H | 3 | **Cut to 1.0 h.** Ranking and latency on the same dev and DL candidates, conditional on a ready adapter. Skip a new head and transfer sweep. |
| G12 | Larger cross-encoder backbone | 4.0 | 6 | M | 8 | **Drop.** Another size point contributes less than a matched count baseline. |
| G13 | Throughput, latency and quality by reranking depth for every backbone | 2.0 | 0.5 | H | 2 | **Cut to 1.0 h.** Reuse depth 20/50/100 exports. Time Ettin, one bi-encoder and one contrasting cross-encoder on common hardware. Skip 200/1,000. |
| G14 | GPU and CPU decision-layer overhead alongside G13 | 0.2 | 0.2 | M | 5 | **Keep.** Include calibration and exact cutoff in latency. Measure the overhead of XL and the simpler control. |
| G15 | Ettin-400M and BGE-M3 features on qtrain58 | 2.5 | 4 | L | 11 | **Drop.** An Ettin 58k output directory already exists locally. Verify current cache provenance before considering any repeat. |
| G16 | Unfreeze two Ettin-150M blocks on qtrain58, ablation only | 4.0 | 1 | M | 7 | **Drop.** It changes the ranking experiment and leaves too little time for the matched decision controls. |
| G17 | 1,024-wide, four-block head after XL beats L | 1.0 | — | L | 12 | **Drop.** Retain the large 512 × 3 model and measure training versus validation error before any further scaling. |
| G18 | Ettin at 1,024 tokens on DL19–23 | 0.5 | 0.5 | L | 11 | **Defer.** First count how often truncation occurs at 512 on the training pools. |
| G19 | Local teacher as a transfer evaluator on BEIR, FreshStack and BRIGHT | 1.5 | 0.5 | L | 10 | **Drop.** Use the collections' own labels and report judgment coverage. Teacher outputs are estimates. |
| G20 | Jev and Gemini through an external API, originally estimated at $12–15 | 0 | 4 on Mac | M | Pending approval | **Exclude.** Text export is unapproved. Budget zero calls and zero dollars. |
| G21 | New Ettin training pools at retrieval depth 100, §5 | 1.0 cap | 1.5 cap | H | New | **Keep.** Isolate the effect of selecting the strongest 32 candidates from a realistic pool. |

The original G1–G20 estimates sum to **46–48 A100 hours** and **44.3 CPU job-hours**, counting the four Mac hours and treating G17's dash as zero. P3–P7 are accounted for separately below.

## 3. What changes from the team's proposed allocation

The original pick was G1, G3, G13, G11, G7, G8, G2 and G14 for 13.2 hours plus 0.8 in reserve. At the stated +30% uncertainty, the jobs alone could take **17.16 hours**. G21 replaces G2, G8 moves to a CPU check, and G3, G11 and G13 get smaller scopes.

The [existing efficiency table](../../baseline/comparisons/06-efficiency/RESULTS.md) already reports bi- and cross-encoder latency and memory. The useful addition is a single matched plot that shows **how much extra time the decision head costs per query**. Separate cached and live scoring, warm up each model, fix precision, record batch size and report median, p95, peak memory and nDCG@10 at each depth. Report the actual measured overhead even if it is large.

## 4. Reviewer's pick

I count the [remaining Qwen-8B cache](nextplan.md#L176-L187) inside the 14 hours until the scheduler confirms the balance. These limits are cumulative across GPUs, including failed attempts. No job is assumed to have started.

| Order | Row and deliverable | A100 h | Running total |
|---|---|---:|---:|
| 0 | Allowance for the existing Qwen cache, only if still outstanding | 3.0 | 3.0 |
| 1 | G1 · DL21–23 features, Ettin first | 1.5 | 4.5 |
| 2 | G21 · Complete the 12k training pools for Ettin | 1.0 | 5.5 |
| 3 | G13 · Matched latency and depth comparison | 1.0 | 6.5 |
| 4 | G14 · Head and policy overhead, measured with G13 when ready | 0.2 | 6.7 |
| 5 | G3 · Local teacher pilot | 0.5 | 7.2 |
| 6 | G3 · Additional training pools only if the pilot passes | 1.5 | 8.7 |
| 7 | G7 · Intermediate layers if the matched comparison fits | 1.5 | 10.2 |
| 8 | G11 · Late interaction if the scorer is ready | 1.0 | 11.2 |
| — | Reserve for overruns, requeues and replay | 2.8 | **14.0** |

**Budget check.** New jobs total 8.2 hours. Even at 1.3 × that estimate plus the 3.0 outstanding hours, the total is 13.66. Check charged hours before each launch. If time slips, cut G11, then G7, then the G3 expansion. Keep unused time in reserve. If the 14 hours already exclude the running job, the extra allowance stays uncommitted.

**CPU plan.** Within the stated 85 job-hours, allow 41 for P3/P4, 2.5 for dense data preparation, 26 for the core P6 comparisons, 4 for a reduced G7 comparison, 1.5 for G21 preparation, 2 for G3/G11/G13/G14 support, 4 for P7 replay and 4 in reserve. This trims the original P6 grid to one primary backbone and one learning rate. CPU checks for G8/G9/G10 use existing outputs within P6. Time the first run before committing the remaining seeds.

- **December 14** — Start v2 preparation on CPU. G21 can run while the corpus is staged. Produce the dense baseline and one complete XL validation run before extending the grid.
- **December 15** — Finish the matched controls and seeds. Freeze the selected recipe, calibration, candidate IDs and model revisions by evening. If dense data missed the previous evening's cutoff, skip G3 expansion and dense training. Use seldev only for the sparse comparison and label dense improvement unresolved.
- **December 16–18** — Replay the frozen configuration, produce tables, review slides and finalize the report. Keep the test labels out of the selection loop.

## 5. Three experiments I would add or change

### G21 · Give the large head realistic competition

[Training](../../src/rerank/data/splits.py#L170-L197) keeps marked positives and samples distractors. [Inference](../../src/rerank/q/train.py#L58-L83) picks the highest-scoring 32 from up to 100 and applies the resulting calibration to the full pool. A head trained on random distractors may see an unusually clear winner.

I joined the local `qtrain.tsv` and `train58.tsv` manifests on query and passage ID. All **383,975** sampled rows matched, with zero grade discrepancies. Completing those 12,000 pools adds **815,609 pairs**. At the measured 734.8 pairs/s, the raw scoring estimate is **0.31 A100 hours**. The one-hour allowance includes setup and writing. Check the cache revision and IDs first and write a separate cache. If full extraction is simpler, 1,199,584 pairs project to 0.45 hours of raw scoring.

Use the same full candidate lists, labels, losses and seeds for both arms. Change only which vectors enter attention during sparse training. At validation and inference, use the serving rule for both. Sparse training still supervises concentration only. A larger pool does not create additional human judgments.

| Arm | Attention input | Probability and count scope |
|---|---|---|
| Sampled | Original sampled 32, including retained positives | All available candidates up to 100 |
| Serving rule | Highest 32 by raw score and passage ID, with no forced positive | The same full pool |

Measure how often the marked positive falls outside the window. Keep those queries in evaluation. In a separate CPU comparison, summarize the scores below rank 32 with the number of remaining candidates, the sum of their reference probabilities and the gap between ranks 32 and 33. Feed identical summaries to the attention and FFN controls. Compare the change in signed count error when depth grows from 32 to 100.

### G1 · Make count supervision meaningful

- Use grade ≥ 2 for binary passage relevance. Pin the [original DL21 passage judgments](https://trec.nist.gov/data/deep2021.html) for validation. Keep the expanded set separate. Group queries by normalized text and ID before building any subpools. Remove overlap with test queries from training and validation.
- [DL22](https://trec.nist.gov/data/deep2022.html) and [DL23](https://trec.nist.gov/data/deep2023.html) propagate judgments to near-duplicates. Use one representative per equivalence class **before** sampling dense training pools. Also report how counts change when duplicates are restored. Preserve the original DL19/20 evaluation pools. Tag the 31 generated DL23 queries using the [track overview, Table 6](https://trec.nist.gov/pubs/trec32/papers/Overview_deep.pdf) and available query metadata.
- For the main dense comparison use the judged intersection of the official reranking list's first 100 candidates. If the lists are unavailable, predeclare one grade-blind, seeded sample of up to 100 judged representatives per query across all three years. Record which construction ran, its depths and empty-pool frequency. A count applies only to the exact pool scored.
- Construct same-size zero-positive and one-positive pairs by swapping one passage where eligible. Report correct abstentions **and** false abstentions on the positive partners. Keep synthetic pairs separate from natural prevalence estimates and calibration.

### G3 · Pay for useful decisions only

Use the documented [Qwen/Qwen3-14B checkpoint](https://huggingface.co/Qwen/Qwen3-14B) locally with thinking disabled. First verify local availability, inference support and throughput. Ask for an aggregate count distribution on one identified pool. Derive answerability from one minus its zero-count probability. Keep count and answerability as the only student targets. Per-passage yes/no values may be aggregated internally under the team's rule, but direct pool outputs make the boundary easier to audit.

1. Reserve a fixed audit sample from DL22/23 for this screen. Fit the comparison baseline on the other training queries. Include natural pools and matched zero-positive and one-positive pairs. Time 100 representative prompts including tokenization and parsing. Check shuffled copies for count drift. Keep DL21 for student selection.
2. Expand only if natural-pool count MAE improves over that baseline, answerability Brier on matched pairs holds or improves and at least 99% of responses parse. This is a proposed screening rule. Reject invalid distributions. If any comparison is unavailable, stop at the pilot.
3. Size the expansion from measured pools per second. Score a fixed random subset of qtrain within the cap. A teacher reading 32 passages supervises only that 32-passage view. Compare with a matched continuation on identical queries and steps. Reuse cached eligible Laya and other-reranker decisions where their pool IDs match.

## 6. How to tell whether the large head earns its size

Use **512 dimensions, three transformer blocks, eight heads per block and a 2,048-wide feed-forward layer** as the flagship. Share the candidate representation. Let three zero-initialized branches adjust the probability of any answer, the expected number of relevant passages given an answer, and concentration across ranks. Start at the calibrated backbone. Keep a positive shared slope and the exact expected-F1 cutoff over 0–10.

One detail in [nextplan.md §3](nextplan.md#L54-L69) matters. Changing answerability also changes the unconditional count. Define the two outputs explicitly so a correction to one cannot silently be scored as a gain in the other.

- Let $a$ denote answerability and $m_+$ the mean count given a nonempty relevance set. Bound $m_+$ between 1 and the pool size. Use $a m_+$ as the **reported expected count** and score it on all natural dense pools. Fit the conditional count branch on positive pools.
- Let $b_i$ be the auxiliary sigmoid probabilities from [the hurdle model](replan.md#L77-L90). After changing concentration, solve the shared logit offset so that $\sum_i b_i/[1-\prod_i(1-b_i)]=m_+$. Then the hurdle marginals sum to $a m_+$. Verify zero corrections reproduce the reference, including the cutoff. Handle empty pools and singletons directly.
- Select **one joint checkpoint**. Picking each branch's best step independently can mix incompatible shared representations. Log per-branch losses to diagnose failures.

### Minimum CPU comparisons in order

| Comparison | What would justify the extra complexity? |
|---|---|
| Source Platt + existing shift vs the same model with one global offset fitted on DL22/23 | Quantifies how much dense calibration alone can recover. Give the head and its controls this same fitted reference. |
| Global offset vs a small score-only model using pool size, top score, gaps and reference count | Shows whether score statistics alone can predict query-specific count errors. |
| Matched pooled FFN vs XL, both with the same inputs and labels | Measures the benefit of candidate attention. |
| XL with count correction disabled vs enabled | Tests whether the count branch explains any improvement in realized F1. |
| 256 × 2, 512 × 2 and 512 × 3 under the same recipe | Separates width from depth. Keep the earlier 64 × 1 result as historical context. |
| XL with human labels vs the same XL plus screened decisions | Measures the teacher's added value at matched update budgets. |

Use Ettin-400M, one fixed learning rate of $10^{-4}$ for neural heads, seeds 13–15 and the same query batches. Pretrain concentration on sparse marks. Fit count and answerability from dense pools. Start by freezing the pretrained attention blocks during dense fitting. At eight dense queries per step, even 500 steps revisit each of 158 queries about 25 times on average. Limit checkpoint comparisons to steps 0, 100, 300 and 500. Average losses within each original query so that repeated views cannot dominate. If time is tight, finish the first four comparisons and G21 before extending the size or teacher grid.

**Selection.** On DL21 choose the lowest seed-averaged query count MAE among checkpoints whose passage Brier and answerability Brier are no worse than the equally calibrated reference. Retain the seldev passage-Brier guard from nextplan against the corresponding source reference. Break ties by lower passage Brier, then earlier step. Keep the reference if no learned row improves count MAE. Report F1 independently. Simpler controls that match XL on the selection metrics take precedence.

**Evidence for the report.** Show changes relative to the strongest validation-selected baseline on identical pools. Report realized set F1, signed count error, MAE, Brier, risk at matched coverage, zero-pool abstention and latency. Give paired query bootstrap intervals per year and pooled, averaging seeds per query first. Verify ordered passage IDs match exactly. A count improvement with flat F1 supports a count-estimation claim. Better cutoff decisions require an actual F1 gain.

## 7. Answers to the four review questions

1. **Is G3 allowed?** Yes, provided the student learns only aggregate decision behavior. Keep teacher passage scores out of the relevance loss, ranking loss and input features.
2. **Which course experiments deserve time?** Prioritize G13 and G14. Add G11 only with a ready scorer. A matched cost comparison answers the course question more directly than G4 or G9.
3. **Should G16 run?** Drop it this round. Existing [same-data encoder experiments](../../baseline/comparisons/05-trained-bi-vs-cross/RESULTS.md) already give the report a training comparison.
4. **What is missing under three GPU hours?** G21 plus the CPU score-only baseline. Together they test whether better candidate selection or simple score statistics explain the gain attributed to a large head.
