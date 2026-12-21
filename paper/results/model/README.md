# DecisionRanker 1.0: model card

DecisionRanker (called LayaRanker-Q in our proposal) takes a query and its candidate passages (BM25 top-100 in all our runs). It returns:
- the ranked list;
- a calibrated probability that each passage is relevant;
- the probability that any candidate is relevant;
- the expected number of relevant candidates;
- how many results to return, where 0 means abstain;
- how clearly answering beats abstaining (the answer margin);
- given the passage texts, which returned passages repeat one above them;
- optionally (`diversify=True`, off by default), the returned list with each repeat swapped for the next distinct candidate.

The frozen reranker fixes the ranking. The trained candidate-aware head produces the calibrated decisions.

## Architecture

```text
query + candidates
  → frozen cross-encoder/ettin-reranker-400m-v1 (rev 5dca362, 400M parameters, not trained)
      per (query, passage): score r_i and pair vector h_i (1024-d)
  ├─ ranking = sort by r_i (ties: descending passage id), which is exactly the reranker's order
  └─ head (51.4M trained parameters), over the whole pool at once:
       [h_i ; z_i = (r_i − μ)/σ] → Linear 1025→1024 + GELU
       → 4 Transformer encoder layers (8 heads, no position embeddings, so the pool is a set)
       → per-passage δ_i + pool shift s = shift(mean of passage states)
       logit_i = A·r_i + B + offset + δ_i + s,   p_i = σ(logit_i)
  → answerability = 1 − Π(1 − p_i),  expected count = Σ p_i
  → return count k ∈ 0..10 = argmax of the exact expected F1 of the top-k prefix (k = 0: abstain)
```

The calibration parameters come from three places:
- **A, B:** Platt scaling on MS MARCO calib queries.
- **offset:** one logit shift fitted on judged TREC DL 2022–23 passages.
- **μ, σ:** statistics of the MS MARCO training scores.

## Training and selection

| Stage | Data | What happens |
|---|---|---|
| Pretraining | 11,991 MS MARCO training pools (up to 32 candidates) | Cross-entropy on the capped count of judged positives (one-hot, 0..9+), through a count classifier that is discarded afterwards; 750 updates at batch 32 |
| Adaptation | TREC DL 2022–23, 158 queries, top-100 | Passage BCE on judged rows, plus log-count error, plus answerability NLL. Output layers only for 50 steps, then the whole head at a low learning rate |
| Selection | TREC DL 2021, 53 queries | Checkpoint 100 had the lowest count MAE among the rows that passed the calibration guards |
| Test | TREC DL 2019 + 2020, 97 queries | One locked reporting pass (`paper/results/locked_test/locked_results.md`) |

No DL 2019–20 data was used for training or selection. This folder carries seed 13, the first of the three predeclared seeds. The test results below are means over seeds 13–15.

## Results on held-out DL 2019 + 2020

| Model | Count MAE | Return-count F1 | Passage Brier | Answerability Brier | ECE (10 bins) |
|---|---|---|---|---|---|
| Platt on MS MARCO calib | 14.39 | 0.315 | 0.193 | 0.101 | 0.210 |
| Platt + DL22/23 offset (fallback) | **8.79** | **0.507** | **0.131** | 0.023 | **0.067** |
| **DecisionRanker head** (seeds 13–15) | 9.05 | 0.499 | 0.134 | **0.022** | 0.091 (seed 13: 0.080) |

Compared with the reranker calibrated on MS MARCO (paired, post hoc, year-stratified bootstrap; paper Section 5.6):
- **Count MAE:** −5.33 relevant passages per query, 95% CI [−6.91, −3.70].
- **F1 of the returned set:** +0.183, 95% CI [+0.135, +0.237].
- **Passage / answerability Brier:** −0.059 [−0.075, −0.043] / −0.079 [−0.116, −0.045].
- **Return length:** +0.034 F1 [+0.010, +0.058] over the best fixed length of the training years (always 8).

Compared with the fallback, the same model with its learned residual at zero:
- **Count MAE:** +0.26, 95% CI [−0.38, +0.90], p = 0.43.
- **F1:** −0.008, 95% CI [−0.022, +0.005], p = 0.24.

So DecisionRanker's decisions are far better calibrated than the MS MARCO Platt fit it starts from, and on these test years the gain comes from the dense-label calibration: we detected no further improvement from the trained head. Development studies run after the test (paper, Section 5.7 and Appendix G) found that pretraining the head on the LLM teachers' count distributions lowers count error while staying within prespecified F1 and answerability tolerances; DecisionRanker v2 packages that recipe (`v2-dev/` on Hugging Face).

`reliability_dl19_dl20.png` shows reliability on judged passages and the predicted against judged count per query. `calibration.json` has the numbers, including DL 2021.

## Running it live (`live_check.json`)

The check used 10 DL 2021 validation queries from raw text. Ettin-400m ran on this Mac's CPU in float32. The results are compared with the cached bfloat16 GPU features that training and evaluation used.
- **Return count k:** identical on 10/10 queries.
- **Returned set:** identical on 7/10. In the other three, one passage at position 10 swapped (mean Jaccard 0.95).
- **Probabilities:** max |Δp| = 0.019. The expected count changed by at most 0.13.
- **Ranking:** Kendall τ ≥ 0.97. The two precisions swap near-tied neighbours, with |Δr| ≤ 0.17.

Latency per query at depth 100:

| Step | Hardware | Median |
|---|---|---|
| Reranker | Apple M5 CPU, 4 threads | 9.3 s |
| Head | Apple M5 CPU | 27 ms |
| Reranker | A100, bfloat16 (cluster measurement) | 168 ms (34 ms at depth 20) |

The folder itself reproduces the locked evaluation path on all 53 DL 2021 pools: max |Δp| = 1.2e-7, with identical return counts.

## Use

```bash
python main.py qfinal ask how many moons does neptune have      # BM25 top-100 → Ettin-400m → head
python main.py qfinal ask --json <query>                          # full response as JSON
```

```python
from decisionranker.model import DecisionRanker
m = DecisionRanker.load("checkpoints/decisionranker")
out = m.predict(query, passages, ids)      # live
out = m.decide(H, R, ids, query)           # from cached reranker outputs
```

Every response carries:
- **Results:** `ranking` (rank, id, score r_i, p_relevant), `answerability`, `expected_count`, `return_count`, `abstain`, `returned`, `expected_f1`, `expected_f1_by_k` (every length 0–10) and `answer_margin` (best non-empty length minus abstaining). `predict`, or `decide` with `texts=`, adds `near_duplicates`: returned passages whose TF-IDF cosine with one above them exceeds 0.8 (recall 0.96–1.00 and precision 0.82–0.90 against NIST's near-duplicate classes on DL 2021–23). With `diversify=True`, each returned repeat is swapped for the next candidate among the first 30 that repeats nothing returned and has p_relevant at most 0.1 lower; k stays, `returned` and `expected_f1` describe the new list, and `diversified` lists what was removed and added.
- **Provenance (`model`):** backbone checkpoint and revision, head sha256 and calibration domain.

On a new domain, refit the offset on a labelled sample from that domain. The head and the ranking stay unchanged:

```python
m.recalibrate(pools, domain="my corpus")   # pools: (H, R, labels) per query; labels 1 / 0 / −1 = unjudged
m.save("checkpoints/decisionranker-mydomain")
```

## Limits

- **Calibration domain:** TREC-style judgements on BM25 top-100 pools of MS MARCO passages. On DL 2019–20 the head is under-confident between p = 0.1 and 0.5, and it under-predicts the count for queries with many relevant passages.
- **Decision model:** the return count assumes passages are independent given p_i. Near-duplicates in the returned list are flagged, not removed, by default: a learned diversity head that replaced them added distinct relevant passages but cost F1 beyond our guard, and so would a perfect duplicate detector. The `diversify` switch adds 0.11 distinct relevant answers per query for −0.004 F1 on DL 2021–23 (`paper/results/diversity` in the code repository).
- **Speed:** on CPU the frozen 400M reranker dominates the cost. Use a GPU for interactive latency.
- **Scope:** English only. It was tested on 97 held-out queries; the intervals above are wide.
