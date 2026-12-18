# LayaRanker-Q — a decision layer for a frozen reranker

**13 December 2026 · Proposed follow-up to [plan.md](plan.md) and [the proposal](../../proposal.md).** The December 13 experiments stay frozen. All new comparisons below are exploratory. No new head has been trained.

## 1. What I would change

**Keep Ettin-400M in charge of ranking. Let a small attention head learn how sharply relevance is concentrated near the top. Give the calibration domain control over how many relevant passages the model expects.** Start with the same Platt probabilities the head has to beat. With the learned correction switched off, every probability and decision must match that baseline.

This gives the project a specific System One task. Given a query and its candidate pool, produce probabilities and decide whether to return one passage, a list, or nothing. The decision layer needs one frozen scoring pass and no generated text. [Dinzinger et al.](https://arxiv.org/abs/2610.32318) found that ranking quality and calibration can favor different fine-tunes. That motivates the division of labor. The design below is a project hypothesis.

**Run one CPU pilot on Ettin-400M.** Keep the existing anchored model, stacks, teachers and RLCD as comparison rows. Defer any new backbone sweep. If the pilot fails validation, retain the simpler baseline and report why.

## 2. Why change the architecture

The current head can change the slope and intercept together. A higher slope can make the top result stand out, while a lower intercept can suppress the rest of the list. Both can help when only one answer is marked. The same update can badly undercount useful passages on a densely judged pool.

The [training sampler](../../src/rerank/data/splits.py) keeps the positives and samples distractors from BM25's top 100. The local `qtrain.tsv` contains 383,975 pairs, **up to 32 per query**. Of the 12,000 pools, 2,482 have no marked positive, 9,466 have one, and 52 have two. An unmarked candidate may still be relevant. [NIST describes the judgment and query-selection differences](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=932336) between MS MARCO and TREC DL.

### A check using the existing Ettin scores

The table uses raw scores and labels from the December 10 Ettin-400M exports under `work/q/ettin-reranker-400m-v1-L512/labels-attn_hurdle-s13/` and the Platt coefficients in the neighboring `report/results.json`. These baseline checks are independent of the older trained head weights. F1 means **realized set F1** after choosing a return length. The two Platt columns use the same exact expected-F1 decision rule with a cap of 10.

| Evaluation pool | Queries | Mean marked relevant | Top 1 | Top 10 | Plain Platt | Platt + source shift |
|---|---:|---:|---:|---:|---:|---:|
| MS MARCO dev, ordinary pools | 1,000 | 0.86 | 0.565 | 0.150 | 0.344 | 0.519 |
| DL19, judged subpools | 43 | 22.44 | 0.141 | 0.454 | 0.276 | 0.445 |
| DL20, judged subpools | 54 | 12.89 | 0.176 | 0.512 | 0.350 | 0.529 |

Two observations determine the controls.

1. **The intercept matters.** [The report](../../src/rerank/q/report.py#L535-L544) fits Platt on ordinary calibration rows and then [fits another shift](../../src/rerank/q/report.py#L488-L506) with weak labels and counterfactual pools. On this export the additional shift was +1.809 logits. Its dev mean return length changed from 0.70 to 2.60. The 0.445 / 0.529 row in [plan.md §5.4](plan.md#L375-L387) uses this extra shift. Retain both baselines under distinct names.
2. **Judgment density alone can change which policy looks good.** Across the same 97 DL pools, top 10 beat top 1 by 0.326 F1. Keeping the scores and candidates fixed and scoring against one uniformly chosen positive per nonempty pool reduced the gap to −0.001. This is an exact average over possible retained positives. With $m>0$ positives and $t$ hits in a prefix of length $k$, the average is $2t/[m(k+1)]$. Empty pools stay empty. This sensitivity check cannot establish how MS MARCO selected its positives or explain the entire transfer gap.

For scale, the phase 2 stack in [plan.md](plan.md#L381-L395) scored **0.395 / 0.484** with the anchored head. The first objective is to close that gap while keeping the ranking identical. An increase in sparse validation F1 alone cannot establish dense transfer.

## 3. Proposed architecture

~~~text
Query and BM25 pool
  └─ Frozen Ettin-400M produces raw scores and pair vectors once
       ├─ Raw scores and passage IDs ──────────────────► fixed ranked list
       ├─ All scores → source calibration ────────────► P(any), conditional mean count
       └─ Top 32 → candidate attention → one scalar ──► concentration of relevance
                                 │
            Match the conditional mean with one shared offset
                                 ↓
           Coherent passage probabilities and count distribution
                                 ↓
            Exact expected F1 for cutoffs 0 through 10
                                 ↓
                 Abstain, serve a list, or route to one passage
~~~

### A. Start from an explicit reference distribution

Use the **Platt + source shift** row as the reference. For every valid candidate in the pool, compute

$$
z_i^0=A r_i+B+\delta_{\mathrm{src}}+\delta_D,\quad
b_i^0=\sigma(z_i^0),\quad
a_0=1-\prod_i(1-b_i^0),\quad
\mu_+=\frac{\sum_i b_i^0}{a_0}.
$$

$A>0$. The source-only experiment fixes $\delta_D=0$. The optional domain offset in §5 requires a separate labeled sample. Here $a_0$ is the reference probability of at least one relevant result and $\mu_+$ is the expected count **given that the pool contains one or more**. Both use all available candidates, including those beyond the attention window.

### B. Learn one bounded correction from the candidate set

Use the existing [candidate block](../../src/rerank/models/head.py) at width 64, two attention heads, FFN width 256, one block and dropout 0.1. Each of the top 32 candidates contributes its frozen vector, standardized raw score, rank fraction and gap to the next score. Use the same score and passage-ID tie rule throughout. Apply masked mean pooling **after** candidate attention so the summary reads the contextualized passage vectors. The last layer emits one scalar $v_q$ and starts with zero weights and bias.

$$
s_q=\exp\!\left(\log(2)\tanh(v_q)\right),\qquad 0.5\le s_q\le2.
$$

Larger $s_q$ makes the top passages stand out more. Smaller $s_q$ spreads probability over more candidates. The bounds are proposed pilot settings. [Adaptive temperature scaling](https://arxiv.org/abs/2207.06211) motivates an input-dependent scale. Here one scale is shared by every passage of the query.

### C. Preserve the mean count while changing concentration

Replace the free learned intercept with a scalar $c_q$ solved separately for each pool. Define

$$
b_i(c)=\sigma(s_q z_i^0+c),\qquad u(c)=1-\prod_i(1-b_i(c)).
$$

Choose $c_q$ such that $\sum_i b_i(c_q)/u(c_q)=\mu_+$. Use the [existing hurdle distribution](../../src/rerank/q/head.py#L176-L188) with $a=a_0$ and $p_i=a_0 b_i(c_q)/u(c_q)$.

This gives three testable properties.

- **Exact starting point.** At $s_q=1$, take $c_q=0$. Then $p_i=b_i^0$ and the entire return policy matches the reference.
- **Order preservation.** Every score gets the same positive scale, shift and probability multiplier. Sort once by the frozen scores and passage IDs.
- **Count preservation.** $\sum_i p_i=a_0\mu_+=\sum_i b_i^0$. The head can improve the distribution across ranks and change the optimal cutoff. Its count MAE and answerability Brier must equal the reference. Their improvement requires an independently evaluated calibration change.

**A two-passage example.** Start with independent probabilities 0.50 and 0.30. The pool has a 0.65 chance of containing an answer and an expected count of 0.80. At $s_q=1$, expected F1 is 0.350 for abstention, 0.450 for one result and 0.483 for two. At $s_q=1.5$, matching the mean raises the one-result utility to 0.490. The other two utilities stay fixed. The decision changes from two results to one while the ranking, answerability and expected count stay the same.

The conditional mean increases with the shared offset for a nonsaturated pool of at least two candidates. Its derivative is the conditional count variance, since each set of size $m$ gets a factor $\exp(mc)$ before normalization. Solve by bracketed bisection in float64 with stable log complements. Use the identity path for singletons, degenerate endpoints or failed convergence and count those fallbacks. An empty pool returns an empty probability vector, zero answerability, zero count and an abstention. The scalar solve is needed only for evaluation and serving under the training loss below.

## 4. Train on the information the labels actually contain

**Condition on the number of marked positives during training.** On an ordinary training pool, let $J$ be the marked set and $m=|J|$. For $0<m<n$ minimize the following loss, averaging once per query.

$$
\mathcal L_q =
\log\!\sum_{S:\,|S|=m}\exp\!\left(s_q A\sum_{j\in S}r_j\right)
-s_q A\sum_{i\in J}r_i
+0.1(\log s_q)^2 .
$$

For the 9,466 single-positive queries this is softmax cross-entropy over the candidates. The 52 two-positive queries need only the unordered pairs. The shared offset cancels for every set of the same size. This is the [conditional Bernoulli construction of Chen and Liu](https://www3.stat.sinica.edu.tw/statistica/j7n4/j7n44/j7n44.htm). It lets the head learn where the marked passages occur without training a count predictor to reproduce the annotation budget. The marking process is still biased. Unjudged passages compete in the denominator.

- Use the original 12k cache on the CPU cluster. Take the full available pool up to 32 during training. Skip pools with no information about relative placement. Reserve positive-removed pairs for diagnostics. Use the same query IDs, batches and seed order across learned controls.
- Start with AdamW, learning rate $10^{-4}$, 64 queries per batch, gradient clip 1, 300 updates, seeds 13–15. Check steps 0, 50, 100, 200 and 300. These are proposed limits for a short pilot. Stop on nonfinite values and inspect the failing pool.
- Keep the new arm labels-only. Preserve the existing matched Laya, other-reranker and RLCD comparisons. Laya supplies only decision behavior. Exclude all of the student's backbones from the reranker teacher group. Keep the original checkpoint as a possible deployment choice even if a continuation experiment forces an update.

### Use one cutoff rule

For each $k=1,\ldots,\min(10,n)$ use the exact independent expected F1 on the ordered $b_i$, multiplied by $a_0/u$. Give $k=0$ utility $1-a_0$. Select the smallest maximizing prefix. Use [the existing dynamic program](../../src/rerank/q/decide.py#L87-L110) for validation, reports and live decisions. [Exact F-measure maximization](https://proceedings.neurips.cc/paper/2011/hash/71ad16ad2c4d81f348082ff6c4b20768-Abstract.html) motivates accounting for the random denominator.

The [current decision and teacher losses](../../src/rerank/q/losses.py#L120-L169) use a ratio of expectations and allow cuts through $n$. Keep these as historical [Choppy-inspired](https://research.google/pubs/choppy-cut-transformers-for-ranked-list-truncation/) surrogates. The new arm uses the conditional loss above and avoids optimizing a second cutoff rule.

## 5. Separate transfer from adaptation

| Experiment | What may be fitted | What the result means |
|---|---|---|
| Source only | Fit the reference on MS MARCO calibration queries. Train the head on qtrain and choose on seldev. Keep $\delta_D=0$. | Can candidate context improve decisions without target labels? |
| DL19 → DL20 | Freeze the head and fit one global $\delta_D$ on DL19 judged subpools. Evaluate once on DL20. | How much does a small, labeled target sample help? |
| DL20 → DL19 | Repeat in reverse, with a fresh offset. | Does the result depend on which year supplied the labels? |

Fit the domain offset on the reference logits by minimizing query-mean passage log loss on grade ≥ 2 versus grades 0–1. Include natural judged subpools with zero positives. Exclude constructed counterfactuals. Apply the **same offset** to both reference and head before computing $a_0$ and $\mu_+$. Fit on one year only, then recompute the other year's predictions. Compare adapted head against adapted Platt, and adapted Platt against source Platt. Report each direction. [Zhuang et al.](https://arxiv.org/abs/2611.11480) motivate a low-parameter calibration control using labeled judgments. Our one-offset version is deliberately small.

Keep the production setting explicit. A previously unseen domain defaults to source calibration with an unverified transfer label. A real domain needs its own disjoint calibration sample to support a local claim about count or answerability. Neither an unjudged pool nor a synthetic removal proves that no relevant passage exists.

## 6. What earns a place in the system

### Minimum comparisons

| Row | What changes | What it tests |
|---|---|---|
| Top 1, top 10, best fixed $k$ and global threshold | Choose tunable cutoffs on calibration data | Value of adapting list length |
| Plain Platt and Platt + source shift | Second row adds the existing source intercept | Effect of recalibration |
| One global $s$ with mean matching | Fit one scalar with the same conditional loss | Whether a global rescaling is enough |
| Pooled FFN with mean matching | Parameter-matched pointwise block and masked mean | Whether attention helps beyond pooled features |
| Candidate attention with mean matching | Full §3 model | Whether query-dependent concentration helps |
| Existing anchored head | Use the completed Ettin run with its recorded recipe | How the new constraint compares with a weight penalty |

**Selection rule for new rows.** Select one common checkpoint per variant using the three-seed mean on seldev. Among steps with query-macro passage Brier no worse than Platt + source shift, maximize realized set F1. Break ties by lower Brier, then earlier step. Include step 0. Promote attention only if its F1 improves over the reference and the fitted global scale, with Brier no worse than either. Favor the simpler FFN if it matches or beats attention on both. Retain the reference if no learned alternative improves it. Do not tune on dev or either DL year.

**Keep T1 and T2 unchanged.** Preserve the five-seed results already reported. Show the proposal's three matched seeds separately if their identities were recorded in advance. Disclose the seed-count change and retain the original selection rules, paired permutation tests and Holm adjustment on the two Ettin primaries. T1's identical step-zero predictions leave the effect of attention unresolved. T2 mixes the effect of the hurdle with how far each arm trained. If the archived histories support it, show step 100 on seldev for both arms as a separate diagnostic. The later head choice and every new DL result remain exploratory.

**What to measure.** Use identical candidates and paired query differences with bootstrap 95% intervals. Report both DL years and the pooled 97 queries. Average each query across seeds before resampling. Keep ensembles as separate rows.

- For ranking, require identical ordered passage IDs, including tied scores. Turn off voting and diversity in this comparison.
- For probability quality, report Brier on judged passages of ordinary pools, reliability bins with counts, and the query-macro Brier used for paired tests. Distinguish pair weighting from query weighting.
- For decisions, recompute the head on judged subpools. Report realized F1, mean $k$, signed count error, count MAE and risk at matched coverage. Show abstention on both zero-relevant pools and their positive counterparts for the same eligible queries. Label sparse dev scores as proxies.
- For transfer, report the source-only result even if it loses. Attribute any gain shared by the adapted head and adapted Platt to calibration. A claim about attention needs the matched FFN comparison.

## 7. Execution plan if the team proceeds

| Date | Work and stopping point |
|---|---|
| Dec 13 | Archive the original results, trainer versions, query IDs and seeds. Keep private caches and passage text out of the release. |
| Dec 14 | Reproduce both Platt rows on CPU. Check the two-passage example, singleton and empty pools, ties, shuffling and padding. Verify identity at $s=1$ and count conservation within $10^{-6}$ on ordinary inputs. |
| Dec 15 | Fit the global scale, FFN and attention arms on Ettin only. Freeze the seldev choice. If all learned rows lose, stop new training. |
| Dec 16 | Run the frozen comparisons and two adaptation diagnostics. Measure added CPU latency, solver fallbacks and score-window sensitivity at depths 20, 50 and 100. |
| Dec 17–18 | Freeze tables and slides. Lead with the encoder tradeoff, the fixed-ranking experiment, the judgment-density check and the gain or loss against equally calibrated Platt. |

Three checks matter before calling a model deployable.

1. **Use current artifacts.** The older local Ettin history contains nonfinite losses. Confirm trainer v2, finite updates and matching split metadata for learned comparisons. The table in §2 uses only frozen scores and labels.
2. **Replay the shipped settings.** [The research report](../../src/rerank/q/report.py#L488-L506) and [the bundle](../../src/rerank/q/predict.py#L247-L317) use different calibration splits and temperature rules. Preserve the historical table. For the deployment comparison, fit both models on the same calibration half, reserve the other half for policy checks, and run the same scale, offset and mean matching offline and live. Avoid a second unconstrained calibration after matching. Save the calibration domain, actual teacher, expected count, $P(\mathrm{any})$, cutoff and routed action.
3. **Check every promised output.** Measure direct-answer precision and coverage separately from list F1. Report the conformal hit rate and set size among pools containing a marked positive, with the calibration population stated. Report triage errors. Verify that [transfer exports](../../src/rerank/q/apply.py#L98-L128) have corresponding metric tables, since [the default report split list](../../src/rerank/q/report.py#L484) omits them.

**The report can already defend one finding.** At fixed ranking, the number of judgments per query can change the relative value of short and long lists. The new experiment asks whether candidate attention adds anything once calibration and expected count are held fixed.
