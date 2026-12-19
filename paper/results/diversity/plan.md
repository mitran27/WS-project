# Diversity head: plan fixed before the run (19 Dec 2026)

This plan was committed before the learned arm (E) was run for the first time. Arms A to D were replayed earlier by
a reviewer on the same data (with a fixed tolerance of 0.05 for arm D), so their rough size was known; arm E had never
been run. DL19/20 are not loaded.

## Data
- DL21, DL22, DL23: 211 queries, 100 candidates each in the frozen Ettin-400m order (ties: descending passage id).
- Relevance: the held-out-year predictions of the v2 recipe (J58, step 100), seeds 13 to 17. Every parameter of a
  test year is chosen on the two other years with the predictions of the same fold model on those years, so the
  test year's labels never reach a choice.
- NIST near-duplicate classes (`work/trecdl/neardupes.txt`) build the labels and the evaluation, never an input.

## The list
For each query and seed, k is the released rule: the k in 0..10 with the highest expected F1 of the probabilities.
k is fixed in every arm; an arm only changes which passages fill the k slots. A list draws from the first 30
candidates.

## Arms
- **A** original order.
- **B** TF-IDF suppression: a passage whose TF-IDF cosine with a kept passage is above 0.8 moves behind the kept
  passages of the first 30.
- **C** the greedy diversity rule of `heads/diversity.py` with TF-IDF cosine and lambda = 0.5 (its old default).
- **D** replacement: a chosen passage that repeats an earlier one (TF-IDF cosine above 0.8) is replaced by the first
  later candidate of the first 30 whose probability is at least its own minus tau and whose cosine with every chosen
  passage is at most 0.8. tau is chosen on the training years from {0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5}.
- **E** the diversity head: the same greedy rule as C with the learned probability that two candidates are in the same
  near-duplicate class in place of the TF-IDF cosine. lambda is chosen on the training years from {0, 0.1, ..., 1}.

The diversity head is a logistic regression (standardised features, L2, C = 1) on six features of a candidate pair:
TF-IDF cosine, cosine of the frozen reranker's pair vectors, word 3-gram Jaccard, word-set Jaccard, absolute raw-score
difference and length ratio. It is trained on every pair within the first 30 candidates of the training years' pools,
with the label "same near-duplicate class".

Choosing tau and lambda: among the grid values whose mean F1 and nDCG@10 on the training years are each at most 0.005
below arm A's, the one with the most distinct relevant classes (ties: the smaller value). With none, the arm returns
arm A's list.

## Measures (per query, averaged over seeds 13 to 17)
- distinct relevant classes in the list (a class counts once if any listed member has grade 2 or more);
- lists holding two passages of one class;
- passage F1 as in the paper (2 hits / (k + judged relevant), k = 0 scores 1 if the query has no relevant passage);
- nDCG@10 of the first 10 positions of the arm's order (gains = grades, ideal from the 100 candidates).

## Rule
Paired differences over the 211 test-year queries (each year tested once), year-stratified bootstrap, 10,000 draws,
seed 13. The diversity head passes if all hold:
1. E - A distinct relevant classes: lower end of the 95% interval above 0;
2. E - D distinct relevant classes: mean above 0;
3. E - A F1 and nDCG@10: means each at least -0.005.

If it passes, DecisionRanker gets an optional diversity output (the default response is unchanged). If it fails, the
paper reports a negative result and the default stays.

## Reported without a rule
- Pairwise quality on the held-out years: AUC and Brier of the head against TF-IDF cosine and vector cosine alone.
- Stopping: with arm E's order, k = argmax over 0..10 of the expected new relevant classes minus c times k, with c set
  on the training years so that the mean k matches arm A's there. Distinct classes, F1, nDCG@10 and mean k against A.
