# DecisionRanker v3 — a decision model for web search

## What the final head predicts today

The [released head](src/decisionranker/model.py#L48) **estimates each passage's relevance in the context of the other candidates**. Its eight attention heads are internal parts of the Transformer. Both v1 and v2 use the same output design.

| Output | Where it comes from |
|---|---|
| Passage adjustment and shared pool adjustment | Two learned linear layers, `delta` and `shift`, add corrections to the calibrated Ettin score. |
| `p_relevant` for each passage | Sigmoid of the corrected score. The target is TREC grade ≥2. |
| Rank and raw score | Frozen Ettin determines the order. The learned adjustments can change probabilities while the order stays fixed. |
| `answerability` | Probability of at least one relevant passage anywhere in the pool, computed as `1 − ∏(1 − pᵢ)` under independence. |
| `expected_count` | Sum of the passage probabilities. Each copy counts as a separate passage. |
| `return_count`, `abstain`, `returned`, `expected_f1` | [Decision logic](src/decisionranker/model.py#L136) selects the prefix of length 0–10 with maximum expected F1. Zero means abstain. |

The ten-bin count classifier is discarded after pretraining. The [older diversity code](src/decisionranker/heads/diversity.py) uses TF-IDF similarity and a greedy rule. The released `DecisionRanker.decide()` uses neither that rule nor a learned novelty score.

## Recommended paper contribution — deciding when another result adds value

**Research question.** Can the model return more distinct relevant evidence at the same list length while preserving relevance? Once that works, can it stop earlier when the remaining results repeat what it has already shown?

For the DL21 query “what is the role of t tubules” (1110996), all ten returned passages were judged relevant. Seven belonged to one [NIST near-duplicate class](https://trec.nist.gov/data/deep2022.html). The list therefore covered only four distinct relevant groups. A text filter raised that to nine groups, at the cost of one relevant passage. This is the trade-off the model should learn.

### What a baseline already achieves

I replayed the saved v2 development predictions at their **original k**. The results average five seeds and 211 queries across DL21–23. The average number returned was 6.36 for every row.

| How the list was selected | Lists with a repeated NIST group ↓ | Distinct relevant groups returned ↑ | Passage F1 ↑ | nDCG@10 ↑ |
|---|---:|---:|---:|---:|
| Current Ettin order and v2 cutoff | 44.5% | 3.148 | 0.4464 | 0.7354 |
| Suppress TF-IDF near-duplicates | 0.0% | 3.361 | 0.4220 | 0.7068 |
| Existing greedy diversity rule, λ = 0.5 | 36.3% | 3.216 | 0.4382 | 0.7261 |
| Replace repeats only with a similarly relevant candidate | 38.0% | 3.227 | 0.4454 | 0.7342 |

The last rule looks for a replacement in ranks k+1 through 30 when a passage repeats an earlier one. It takes the first candidate whose relevance probability is at most 0.05 below the original and whose TF-IDF cosine with every current result is ≤0.8. The 0.05 tolerance is an exploratory choice. NIST group IDs enter only the evaluation.

That simple rule gained **0.080 distinct relevant groups per query** (approximate paired 95% interval +0.037 to +0.122). F1 changed by −0.0010 (−0.0036 to +0.0015). The coverage gain was largest on DL21. These are development results with incomplete judgments. They motivate a test on fresh queries. They do not establish equivalence on F1.

<details>
<summary>Reproduce the four rows from local predictions, without loading a model</summary>

Run the Python below from the project root with `src` on `PYTHONPATH` and the local `work/` caches. It uses each year's held-out J58 step-100 files, seeds 13–17. Errors are averaged by query before computing year-stratified paired normal intervals. Distinct groups count once if any returned member has grade ≥2. Unjudged passages receive no gain. nDCG@10 uses ten ranked positions within the 100 candidates even when k is smaller. The hard filter moves repeats behind the other candidates in the first 30 positions.

```python
import csv
from pathlib import Path
import numpy as np
from decisionranker.decision import expected_f1_curve
from decisionranker.heads.diversity import similarity, diversify

work = Path("work")
group = {}
for line in (work / "trecdl/neardupes.txt").read_text().splitlines():
    g, pid, *_ = line.split()
    group[pid] = g

def alternatives(p, sim, k):
    keep, later = [], []
    for i in range(30):
        repeated = any(sim[i, j] > .8 for j in keep)
        (later if repeated else keep).append(i)
    chosen = list(range(k))
    for pos, i in enumerate(chosen):
        if not any(sim[i, j] > .8 for j in chosen[:pos]):
            continue
        for j in range(k, 30):
            if p[j] >= p[i] - .05 and all(sim[j, t] <= .8 for t in chosen):
                chosen[pos] = j
                break
    base = list(range(100))
    return [base, keep + later + base[30:],
            diversify(p, sim, np.arange(100), .5).tolist(),
            sorted(chosen) + [i for i in base if i not in chosen]]

def metrics(order, k, grade, groups):
    selected = order[:k]
    hits = [i for i in selected if grade[i] >= 2]
    repeated = len({groups[i] for i in selected}) < k
    distinct = len({groups[i] for i in hits})
    denom = k + (grade >= 2).sum()
    f1 = 2 * len(hits) / denom if denom else 1.
    gain = grade.clip(min=0)
    w = 1 / np.log2(np.arange(2, 12))
    ideal = np.sort(gain)[::-1][:10] @ w
    ndcg = gain[order[:10]] @ w / ideal if ideal else 0.
    return [repeated, distinct, f1, ndcg]

results = []
for year in ["dl21", "dl22", "dl23"]:
    path = work / "features/ettin-reranker-400m-v1-L512" / year
    scores = np.load(path / "scores.npy")
    queries = {}
    with (path / "pairs.tsv").open() as f:
        for n, r in enumerate(csv.DictReader(f, delimiter="\t")):
            queries.setdefault(r["qid"], []).append(
                (round(float(scores[n]), 6), r["pid"], int(r["grade"])))
    corpus = work / "trecdl" / year / "passages.tsv"
    texts = dict(s.split("\t", 1) for s in corpus.read_text().split("\n") if s)
    preds = [np.load(work / f"t58/outputs/J58-{s}-{year}.npz")[year + "_100"]
             for s in range(13, 18)]
    for i, row in enumerate(queries.values()):
        _, ids, labels = zip(*sorted(row, reverse=True))
        sim = similarity([texts[pid] for pid in ids])
        groups = [group[pid] for pid in ids]
        seeds = []
        for pred in preds:
            p = pred[i].astype(float)
            k = int(np.argmax(expected_f1_curve(p, max_k=10)))
            seeds.append([metrics(o, k, np.array(labels), groups)
                          for o in alternatives(p, sim, k)])
        results.append(np.mean(seeds, axis=0))

data = np.array(results)
print(data.mean(axis=0))
delta = data[:, 3] - data[:, 0]
folds = np.split(delta, [53, 129])
se = np.sqrt(sum(len(a) * a.var(axis=0, ddof=1) for a in folds)) / len(delta)
print(delta.mean(axis=0) + np.array([[-1.96], [1.96]]) * se)
```

</details>

### One new head, two decisions

Expose two additional outputs. For each result, `p_new_relevant` estimates the chance that it adds a relevant group to the results already chosen. For the list, `expected_distinct_relevant` sums those successive probabilities. A passage can have high relevance and low novelty. For example, a passage with 90% relevance and a 10% chance of adding a new group conditional on relevance contributes 0.09 expected new groups.

1. **Predict incremental relevance.** Given the query, selected passages S and candidate i, predict the probability that i is relevant and adds a previously unseen relevant group. Feed a small network the frozen candidate state, a summary of S, the existing relevance probability, maximum text similarity and the score gap. Start with a logistic regression on the scalar features as a baseline.
2. **Train with labels already available.** A judged relevant passage earns one if its group has no earlier relevant member. Judged irrelevant passages and repeated relevant group members earn zero. Mask ambiguous cases involving missing judgments. Use binary cross-entropy averaged within each query. Use the NIST IDs to construct labels, never as input features. Split by query before generating examples and check duplicate overlap across folds. The saved Jev and Gemini count targets lack passage identities for novelty supervision.
3. **Test replacement before changing length.** Freeze k and compare the learned selector with every row above and [maximal marginal relevance](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf). Keep the paper's frozen order as a separate control. In the fixed-order experiment, allow only the cutoff to change.
4. **Test stopping separately.** Compare predicted incremental value with a cost per additional result set on training folds. For a fixed ranking, choose the prefix maximizing cumulative predicted new relevant groups minus length cost, including the empty option. Report coverage versus average length. A low novelty score can mean “already covered.” Evidence sufficiency is a separate decision about whether the returned set answers the question.
5. **Define success before evaluating.** My suggested criterion is greater distinct relevant coverage than the selective replacement rule, with F1 and nDCG@10 each within 0.005 absolute of the original system. Use paired query intervals, report each year, and check fully judged lists separately. Repeat a high-scoring passage several times and measure how much confidence, list length and distinct coverage drift. If the simple rule wins, report that result.

**Scope of the claim.** The current labels support a claim about near-duplicate suppression. Different text can convey the same fact. To claim broader intent diversity, add human subtopic judgments or a [TREC Web diversity benchmark](https://trec.nist.gov/pubs/trec20/papers/WEB.OVERVIEW.pdf) and report [α-nDCG](https://cormack.uwaterloo.ca/novelty.pdf) and subtopic recall. For this paper, I would prioritize the novelty and stopping experiments. The other heads below can remain future work.

## Broader roadmap for a Jev-style search model

**Keep Ettin and the v2 candidate encoder. Train the model to decide whether to show the current results, inspect more candidates, or abstain.** For a support application, the most important missing prediction is whether the specific passages being returned provide enough evidence for the user's request.

The useful analogy with [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) and [Gemini Decisions](https://aistudio.google.com/docs/decisions-api) is that software receives structured judgments with probabilities it can act on. DecisionRanker can specialize in a fixed set of search decisions. Learning to change the order is a separate claim that needs ranking evidence.

## What the folder shows

- **v1 already decides how many results to show.** On 97 locked queries it scored 0.499 F1 versus 0.465 for the best training-year fixed length and 0.507 for the simple calibrated offset. It returned results for both queries with zero judged relevant passages. [Return-length results](paper/results/tables/fixed_length.md)
- **v2 already learned from Jev.** Pretraining used count distributions on 58,180 pools. Across three held-out development years the recipe reduced full-pool count error from 6.54 to 5.63 passages versus the offset. F1 was 0.446 versus 0.449. The 12k Jev/Gemini mixture reached 5.65 count error. More teacher calls are a low priority. [Development results](paper/results/tables/teacher58.md)
- **A relevant passage somewhere in the pool is a weak reason to trust a response.** After calibration, the [support demo](paper/results/answer_engine/outputs.json#L983) gave the Garmin watch question 0.797 probability of some relevant article and returned two generic app-pairing articles. Neither explained Garmin pairing. This should be a handoff case.

### A direct check using the saved Jev and Gemini results

I matched the exact 32 passage IDs the teachers saw on each of 211 DL21–23 queries. Lower is better for both metrics.

| Saved predictions | Mean absolute count error, capped at 9 | Brier score for any relevant passage |
|---|---:|---:|
| Jev 1.14 | 2.031 | 0.0689 |
| Gemini Decision 1 | 2.134 | 0.1150 |
| Ettin with the training-years offset | 2.020 | 0.0735 |
| DecisionRanker v2 recipe, held-out year | 2.135 | 0.0745 |

**This comparison leaves the gap to Jev unresolved.** The estimated v2 minus Jev count-error difference was +0.104 passages, with an approximate 95% interval of −0.178 to +0.386. Only 7 of 211 sets were fully judged. All 18 sets with zero judged positives contained unjudged passages. Those are the first cases I would send for human review.

<details>
<summary>How I checked the saved predictions and what the numbers mean</summary>

I matched `qid`, offsets and ordered passage IDs in `work/teachers/{jev,gemini}/dl2{1,2,3}.npz` to the Ettin feature cache. Ties changed membership in 82 windows compared with taking the first 32 rows in report order. I verified the scores and grades against `work/t58/dev3.pt` and reproduced the full-pool MAEs in the development table.

For each year I used the corresponding held-out predictions in `work/t58/outputs/J58-<seed>-<year>.npz`, step 100, averaging errors per query over seeds 13–17. Those predictions had context from all 100 passages. I restricted the probabilities to the teacher IDs and computed the count distribution under independence, pooling counts of nine or more into bin nine. The offset used the same IDs and fold. The teachers supplied their count distributions and direct `p_any`. The target was the number of judged grade ≥2 passages, capped at nine, and whether that number exceeded zero. The interval uses paired query differences and a year-stratified normal approximation.

The teachers saw truncated passage text and were asked whether passages contained an answer. Human relevance grades only approximate that question. This is an exploratory comparison on reused development data. A controlled comparison should also run the local model with exactly 32 inputs and obtain complete judgments.

</details>

## Longer-term changes for the search application

### 1. Make the decision visible to callers

In [model.py](src/decisionranker/model.py#L136), preserve the existing fields and expose `p_any_relevant` as a clearer name for `answerability`. Return the already computed `utility_by_k`, `best_nonempty_k`, `answer_margin`, chosen `action`, and a short reason code. Reuse the curve in [the support app](src/decisionranker/app/answer_engine.py#L68).

`answer_margin = best expected F1 for k ≥ 1 − expected F1 for k = 0`

This margin ordered queries for selective answering much better than pool answerability in v1. Area under the risk–coverage curve fell from 0.545 to 0.356. The offset reached 0.349. Use the margin as a baseline for deciding which queries to answer first. It measures expected F1 gain and has no interpretation as a probability of correctness. [Risk–coverage results](paper/results/tables/risk_coverage.md)

### 2. Train on the evidence users actually receive

```text
Query and candidates → frozen Ettin → v2 attention over candidates
                                      ├─ existing relevance and count estimates
                                      ├─ new evidence score for each top k, k = 1…10
                                      └─ new estimate of the benefit of going deeper
                                                    ↓
                                 RETURN(k)  /  EXPAND  /  ABSTAIN
```

Start with a small network over the pooled top-k candidate states, their scores, score gaps, duplicate count and k. Freeze the current probabilities. Train one shared predictor across k and keep all versions of each query in the same split.

**Reuse both teachers.** The [v2 recipe](src/decisionranker/pipeline/teacher58.py#L111) pretrains on count distributions. Test whether adding a second training target helps. Predict the teachers' saved `p_any` on their exact 32 passages, then adapt the predictor to shorter lists using human labels. Compare Jev alone, a 50/50 mix where both answered, and the existing count-only recipe on identical training queries. Apply the existing calibration exclusions. On 19 of the 211 development queries the two teachers' direct probabilities differed by at least 0.50. These are useful review cases. Keep them out of the final test.

- **Web search.** Start with `p_hit_at_k`, the chance that at least one of the first k passages is relevant. Positive examples need one judged hit. Negative examples need all k judged negative. Mask uncertain cases. Compare against the simple baseline `1 − product(1 − p_i)` over those k passages.
- **Answer or support mode.** Add `p_sufficient_at_k` only after people label whether the displayed set fully addresses the question. Include wrong products, near duplicates, partial answers and conflicting evidence. Use teacher disagreement to prioritize review. The saved teacher counts cannot identify which passage answers the question.
- **Policy.** Keep expected F1 for ordinary search. In support mode, if an unsupported response costs five units, handoff costs one and a supported response costs zero, answer only when calibrated sufficiency exceeds 0.80. This is an illustrative cost choice. Validate it on separate queries. In [the app metrics](src/decisionranker/app/answer_engine.py#L118), split “returned something” from “returned a relevant article” and “fully supported the answer.”

### 3. Learn when to spend more compute

In the saved candidate order, **34 of 211 queries** gained their first judged relevant passage between positions 21 and 100. Replay a two-stage search. Score 20 candidates first, then optionally score the remaining 80. Train on the actual change in returned-set quality minus a latency penalty. The decision to expand may use only information available at depth 20. Compare against always scoring 20 and always scoring 100. Report F1, missed hits, expansion rate and end-to-end p95 latency. The 34 cases show potential, with the realized gain still to be measured.

### 4. Test learned reranking separately

Keep Ettin as the default order. For an experimental order, reuse the conditional grade idea in [head.py](src/decisionranker/heads/head.py#L111). Keep `p = P(grade ≥ 2)` fixed. Learn `d = P(grade 1 | grade < 2)` and `e = P(grade 3 | grade ≥ 2)` from judged passages. Sort by expected grade `(1−p)d + p(2+e)`, then recompute the cutoff and evidence scores. Full-pool probabilities and counts stay fixed.

Compare with Ettin, fixed Ettin+BGE fusion and the [existing learned fusion](paper/results/tables/learned_ranking.md). The latter reached 0.8034 nDCG@10 versus 0.7927 for Ettin, with an uncertain gain over fixed fusion. Promote a new order only if ranking improves and returned-set quality holds up.

## Training and release plan

1. **Use cached predictions first.** Review the 18 ambiguous zero-positive sets, then other teacher disagreements. Reserve a fresh, fully judged evaluation set with naturally sampled queries and a separately reported challenge set of genuine no-answer cases.
2. **Use future GPU time for controlled comparisons.** Reuse the cached Ettin vectors and the [leave-one-year-out protocol](src/decisionranker/pipeline/teacher58.py). Compare the offset, unchanged J58, J58 plus the evidence predictor, then add expansion and graded ranking separately. Use seeds 13–17. Compare 100 and 300 adaptation steps within training folds. Keep teacher targets confined to their exact 32 passages. Fit calibration and action thresholds inside each training fold.
3. **Judge the actions.** At matched coverage, require fewer unsupported responses than the offset and current v2. At matched latency, require better search quality. Report paired intervals, per-year results, calibration, false abstentions and count error. Keep DL19/20 locked. The packaged v2 has seen all three development years, so use fold-specific models for development comparisons.

**The first milestone is to return useful results more often at the same error budget.** In the [paper's support discussion](paper/main.tex#L588), tie the cost threshold to sufficient evidence in the displayed results. Keep the current v1 findings and the v2 development study distinct from the proposed v3 experiments.
