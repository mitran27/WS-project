# Results

Every number in the paper comes from a file in this folder; `paper/SOURCES.md` maps each table, figure and sentence to its file. Intervals are 95% paired bootstrap intervals.

Can't view Markdown? Open [README.pdf](README.pdf), the same page as a PDF with its figures.

## At a glance

| Question                                                      | Answer                      | Key number                                                                                      | File                                                           |
| ------------------------------------------------------------- | --------------------------- | ----------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| Which architecture reranks better in domain?                  | Cross-encoders              | +0.031 MRR@10, best vs. best on MS MARCO dev                                                    | [part1/REPORT.md](part1/REPORT.md)                             |
| Does the lead hold out of domain?                             | It depends on training data | bi-encoders tie or win on BRIGHT and FreshStack; cross-encoders keep BEIR and negation (+0.282) | [part1/REPORT.md](part1/REPORT.md)                             |
| Is the in-domain gap architectural?                           | Yes                         | +0.089 MRR@10 with identical training                                                           | [tables/matched_supervision.md](tables/matched_supervision.md) |
| Can our own encoder match the best published one?             | Yes                         | 0.645 vs. 0.636 MRR@10 on MS MARCO dev                                                          | [tables/distillation.md](tables/distillation.md)               |
| Can DecisionRanker decide whether to answer and where to cut? | Yes                         | F1 of the returned set 0.315 → 0.499                                                            | [locked_test/locked_results.md](locked_test/locked_results.md) |
| Does a per-query length beat a fixed one?                     | Yes                         | +0.034 F1 [0.010, 0.058]                                                                        | [tables/fixed_length.md](tables/fixed_length.md)               |
| Does it know which queries to answer?                         | Yes                         | risk–coverage area 0.496 → 0.356                                                                | [tables/risk_coverage.md](tables/risk_coverage.md)             |
| Do LLM teachers help?                                         | Yes                         | count error −0.91 [−1.74, −0.11] over three held-out years                                      | [tables/teacher58.md](tables/teacher58.md)                     |
| Does it transfer to new collections?                          | Yes                         | +0.167 F1 [0.125, 0.210] on 13 BEIR collections, 14 labels each                                 | [unseen/adapt.json](unseen/adapt.json)                         |
| Does it work as an application?                               | Yes                         | help-centre F1 0.71 → 0.82; all 20 decisions reproduced                                         | [answer_engine/outputs.json](answer_engine/outputs.json)       |

## Part I: bi-encoders vs. cross-encoders

Every model reranks the same candidates ([tables/distillation.md](tables/distillation.md)). The best value in each column is in bold.

| Model                                               | MS MARCO dev MRR@10 | TREC DL nDCG@10 |  BEIR (5) | BRIGHT (12) | FreshStack |     NevIR |
| --------------------------------------------------- | ------------------: | --------------: | --------: | ----------: | ---------: | --------: |
| Best published cross-encoder                        |               0.636 |       **0.743** |     0.525 |       0.169 |      0.244 | **0.471** |
| Best published bi-encoder                           |               0.604 |           0.707 |     0.514 |       0.170 |  **0.289** |     0.189 |
| **Ours:** ModernBERT-large cross-encoder, distilled |               0.645 |           0.737 | **0.545** |       0.144 |      0.153 |     0.401 |
| Teacher: Ettin-400m                                 |           **0.656** |       **0.743** |     0.519 |   **0.179** |      0.268 |     0.446 |

- Our distilled encoder beats the best published cross-encoder on MS MARCO dev (0.645 vs. 0.636) and has the highest BEIR (5) mean of any model, above its own teacher.
- With identical batches, negatives and loss, our cross-encoder still leads its bi-encoder twin by +0.089 MRR@10 (0.603 vs. 0.514, [tables/matched_supervision.md](tables/matched_supervision.md)).

![Best cross-encoder minus best bi-encoder per collection](part1/figures/fig-gaps.png)

*Best cross-encoder minus best bi-encoder on each collection. Right of zero, the cross-encoder is better; an interval crossing zero is not significant.*

The full report, with every model and collection, is [part1/REPORT.md](part1/REPORT.md) (also as [PDF](part1/REPORT.pdf)); its figures are in [part1/figures/](part1/figures/).

## Part II: DecisionRanker

**Locked test, TREC DL 2019–20** (97 queries, one reporting pass; [locked_test/locked_results.md](locked_test/locked_results.md))

| Decisions from                                        | F1 of returned set ↑ | Count error ↓ | Answerability Brier ↓ |
| ----------------------------------------------------- | -------------------: | ------------: | --------------------: |
| The reranker's own calibration (Platt on MS MARCO)    |                0.315 |         14.39 |                 0.101 |
| **DecisionRanker**, offset only (head output at zero) |            **0.507** |      **8.79** |                 0.023 |
| **DecisionRanker** with its head                      |                0.499 |          9.05 |             **0.022** |

Both DecisionRanker rows beat the reranker's own calibration on every measure. Most of the gain comes from fitting on dense labels; the head adds most on new collections (below).

**Transfer to 13 unseen BEIR collections** (621 held-out questions; [unseen/metrics.json](unseen/metrics.json) and [unseen/adapt.json](unseen/adapt.json))

| Policy                                                             |      F1 ↑ | Count error ↓ |
| ------------------------------------------------------------------ | --------: | ------------: |
| Best fixed list length (no model)                                  |     0.407 |             – |
| DecisionRanker, TREC calibration, no adaptation                    |     0.512 |          2.27 |
| **DecisionRanker**, offset refitted on 14 labelled questions       |     0.574 |          1.32 |
| **DecisionRanker**, teacher-pretrained head (chosen on validation) | **0.585** |      **1.27** |
| Perfect knowledge of the answers (upper bound)                     |     0.822 |             – |

The head significantly lowers count error (−0.049 [−0.072, −0.029]) and raises F1 (+0.009 [0.001, 0.016]) on these collections ([unseen/head_transfer.json](unseen/head_transfer.json)).

![Reliability of DecisionRanker's probabilities on TREC DL 2019+2020](model/reliability_dl19_dl20.png)

*Left: predicted probability against the observed share of relevant passages; the dashed line is perfect calibration. Right: predicted against true number of relevant passages per query.*

More detail: [tables/vs_platt.md](tables/vs_platt.md) (paired intervals), [tables/fixed_length.md](tables/fixed_length.md), [tables/risk_coverage.md](tables/risk_coverage.md), [tables/teacher58.md](tables/teacher58.md) (three held-out years), and the model card [model/README.md](model/README.md).

## More experiments

| Experiment                                        | Result                                                                                                     | File                                                                                     |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Bi-encoders as first-stage retrievers             | Recall@100 over BM25: +0.163 on MS MARCO dev, +0.174 on DL19, +0.171 on DL20                               | [part1/REPORT.md](part1/REPORT.md) (Section 5.5)                                         |
| Rerank more candidates (BEIR, top 100 vs. top 30) | nDCG@10 0.455 → 0.494 (+0.039 [0.027, 0.052]); MRR@10 0.564 → 0.603                                        | [unseen/depth_compare.json](unseen/depth_compare.json)                                   |
| Depth and head together (chosen on validation)    | +0.026 F1 [0.006, 0.047] on held-out BEIR questions                                                        | [unseen/depth_compare.json](unseen/depth_compare.json)                                   |
| Choosing the length, beyond abstaining            | +0.020 F1 [0.008, 0.033] over a fixed length with the same abstentions                                     | [unseen/abstain_fixed.json](unseen/abstain_fixed.json)                                   |
| More labels per collection (64 instead of 14)     | +0.019 F1 [0.003, 0.035] on 11 collections                                                                 | [unseen/adapt2.json](unseen/adapt2.json)                                                 |
| Count students distilled from the LLM teachers    | imitation error 0.028 vs. 0.227 when trained on labels; DL21 count error 8.84 vs. 9.74                     | [tables/students.md](tables/students.md)                                                 |
| Speed                                             | the head adds 27 ms per query on a laptop CPU; the reranker scores 100 candidates in 168 ms (median, A100) | [model/README.md](model/README.md), [tables/latency_a100.json](tables/latency_a100.json) |

The paper's Appendix C lists every Part II variant we tried and the evidence that decided it.

## Where to look

`.md` files are readable tables; `.json` files hold the same numbers for scripts. The `.py` files in `unseen/` and `depth/` recompute their JSON.

| Folder                           | Open first                                         | Contents                                                                             |
| -------------------------------- | -------------------------------------------------- | ------------------------------------------------------------------------------------ |
| [part1/](part1/)                 | [REPORT.md](part1/REPORT.md)                       | Part I report, results and figures                                                   |
| [locked_test/](locked_test/)     | [locked_results.md](locked_test/locked_results.md) | The single locked test, with its hash manifest                                       |
| [tables/](tables/)               | [vs_platt.md](tables/vs_platt.md)                  | Every other table: Part I controls, Part II comparisons, teachers, development years |
| [unseen/](unseen/)               | [metrics.json](unseen/metrics.json)                | Transfer to 13 unseen BEIR collections                                               |
| [depth/](depth/)                 | [depth_replay.json](depth/depth_replay.json)       | Candidate depth: 20, 50 or 100 BM25 candidates                                       |
| [model/](model/)                 | [README.md](model/README.md)                       | Model card, calibration constants, live checks                                       |
| [answer_engine/](answer_engine/) | [outputs.json](answer_engine/outputs.json)         | The released model's decisions on the help centre                                    |
| [diversity/](diversity/)         | [results.md](diversity/results.md)                 | Diversity study and its plan                                                         |
