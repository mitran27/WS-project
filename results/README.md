# Results

This folder holds every result of Project 16. Each number in the paper comes from a file here; `paper/SOURCES.md` maps every table, figure and sentence to its file. Intervals are 95% paired bootstrap intervals over queries. A PDF of this page together with every result file is [results.pdf](results.pdf).

## 1. Overview

Part I compares published and self-trained bi-encoders and cross-encoders on identical candidates. Cross-encoders rerank better in domain, and the gap remains when both architectures are trained identically. Out of domain, the training data matters more than the architecture. Part II adds DecisionRanker, a calibrated decision layer on the Ettin-400m reranker. It decides whether to answer and where to cut the list. Its decisions improve on the reranker's own calibration on the locked TREC test and transfer to 13 unseen collections. Table 1 lists the headline results; Sections 2 and 3 give the detail.

**Table 1.** Headline results. "Reference" is the comparison each result is measured against; the gain is the paired difference.

| Experiment                                       | Measure                           | Reference                          | Result                   | Gain [95% CI]           |
| ------------------------------------------------ | --------------------------------- | ---------------------------------- | ------------------------ | ----------------------- |
| Cross- vs. bi-encoder, published models          | MS MARCO dev MRR@10               | best bi-encoder 0.604              | best cross-encoder 0.636 | +0.031                  |
| Cross- vs. bi-encoder, identical training (ours) | MS MARCO dev MRR@10               | bi-encoder 0.514                   | cross-encoder 0.603      | +0.089 [0.072, 0.106]   |
| Distilled ModernBERT-large cross-encoder (ours)  | MS MARCO dev MRR@10               | best published cross-encoder 0.636 | 0.645                    | +0.009                  |
| DecisionRanker, locked test (TREC DL 2019–20)    | F1 of the returned set            | reranker's own calibration 0.315   | 0.499                    | +0.183 [0.135, 0.237]   |
| DecisionRanker, locked test                      | count error (relevant per query)  | reranker's own calibration 14.39   | 9.05                     | −5.33 [−6.91, −3.70]    |
| Per-query list length                            | F1 of the returned set            | best fixed length 0.465            | 0.499                    | +0.034 [0.010, 0.058]   |
| Selective answering                              | risk–coverage area (lower better) | reranker's own calibration 0.496   | 0.356                    | −0.140 [−0.192, −0.095] |
| LLM-teacher pretraining, three held-out years    | count error                       | offset 6.54                        | 5.63                     | −0.91 [−1.74, −0.11]    |
| Transfer to 13 unseen BEIR collections           | F1 of the returned set            | best fixed length 0.407            | 0.574                    | +0.167 [0.125, 0.210]   |
| Help-centre answer engine, 10 held-out questions | F1 of the returned set            | TREC DL offset 0.71                | 0.82                     | +0.11                   |

## 2. Part I: bi-encoders versus cross-encoders

### 2.1 In-domain and out-of-domain quality

Among published models, the best cross-encoder leads the best bi-encoder by +0.031 MRR@10 on MS MARCO dev and by +0.036 nDCG@10 on the full-collection TREC DL task. Out of domain the lead depends on the collection (Figure 1). Cross-encoders keep a small lead on BEIR (+0.011) and a large one on the NevIR negation test (+0.282). Broadly trained bi-encoders tie on BRIGHT (−0.001) and win on FreshStack (−0.045). Models trained only on MS MARCO transfer worst, whatever their architecture ([part1/REPORT.md](part1/REPORT.md)).

**Table 2.** Best models on identical candidates. Our distilled encoder and its teacher are included for comparison; bold marks the best value in each column. Source: [tables/distillation.md](tables/distillation.md).

| Model                                           | MS MARCO dev MRR@10 | TREC DL nDCG@10 |  BEIR (5) | BRIGHT (12) | FreshStack |     NevIR |
| ----------------------------------------------- | ------------------: | --------------: | --------: | ----------: | ---------: | --------: |
| Best published cross-encoder                    |               0.636 |       **0.743** |     0.525 |       0.169 |      0.244 | **0.471** |
| Best published bi-encoder                       |               0.604 |           0.707 |     0.514 |       0.170 |  **0.289** |     0.189 |
| Ours: ModernBERT-large cross-encoder, distilled |               0.645 |           0.737 | **0.545** |       0.144 |      0.153 |     0.401 |
| Teacher: Ettin-400m                             |           **0.656** |       **0.743** |     0.519 |   **0.179** |      0.268 |     0.446 |

![Best cross-encoder minus best bi-encoder per collection](part1/figures/fig-gaps.png)

**Figure 1.** Best cross-encoder minus best bi-encoder on each collection, with 95% paired bootstrap intervals. Right of zero, the cross-encoder is better; an interval crossing zero is not a significant difference.

### 2.2 Architecture versus supervision

Two controls with our own ModernBERT encoders separate the architecture from the training data. Trained with the same batches, negatives and loss, the cross-encoder still leads its bi-encoder twin by +0.089 MRR@10 (0.603 vs. 0.514) and by +0.060 nDCG@10 on TREC DL, so the in-domain gap is an effect of the architecture ([tables/matched_supervision.md](tables/matched_supervision.md)). Distilled from Ettin-400m, our ModernBERT-large cross-encoder reaches 0.645 MRR@10, above the best published cross-encoder (0.636). It also has the highest BEIR (5) mean of any model in the study, above its own teacher (0.545 vs. 0.519; [tables/distillation.md](tables/distillation.md), [tables/distillation_beir.md](tables/distillation_beir.md)).

## 3. Part II: DecisionRanker

### 3.1 Locked test on TREC DL 2019–20

The locked test is a single reporting pass on 97 queries that were never used for training or selection (Table 3). Against the reranker's own calibration, DecisionRanker raises the F1 of the returned set from 0.315 to 0.499 and lowers the count error from 14.39 to 9.05 relevant passages per query. It also lowers the answerability Brier score from 0.101 to 0.022. Most of this gain comes from fitting on dense TREC labels: on these years, the model with its head output at zero (the offset row) performs as well as the full model. Figure 2 shows the calibration.

**Table 3.** Locked test on TREC DL 2019+2020 (97 queries, seeds 13–15 averaged). Lower is better for count error and Brier. Source: [locked_test/locked_results.md](locked_test/locked_results.md), with paired intervals in [tables/vs_platt.md](tables/vs_platt.md).

| Decisions from                                     | F1 of returned set | Count error | Answerability Brier |
| -------------------------------------------------- | -----------------: | ----------: | ------------------: |
| The reranker's own calibration (Platt on MS MARCO) |              0.315 |       14.39 |               0.101 |
| DecisionRanker, offset only (head output at zero)  |          **0.507** |    **8.79** |               0.023 |
| DecisionRanker with its head                       |              0.499 |        9.05 |           **0.022** |

![Reliability of DecisionRanker's probabilities on TREC DL 2019+2020](model/reliability_dl19_dl20.png)

**Figure 2.** Left: predicted probability of relevance against the observed share of relevant passages; the dashed line is perfect calibration, and the expected calibration error (ECE) falls from 0.210 to 0.091. Right: predicted against true number of relevant passages per query.

### 3.2 List length and selective answering

Choosing the list length per query, from the expected F1, beats the best fixed length of the training years by +0.034 F1 [0.010, 0.058] ([tables/fixed_length.md](tables/fixed_length.md)). Ordering queries by DecisionRanker's answer margin also identifies which queries to answer. The area under the risk–coverage curve falls from 0.496 to 0.356 ([tables/risk_coverage.md](tables/risk_coverage.md)).

### 3.3 LLM-teacher pretraining

Two LLM decision teachers, Jev 1.14 and Gemini Decision 1, labelled how many passages of each training pool are relevant. In a leave-one-year-out study over TREC DL 2021–23 (211 held-out queries, five seeds), every learned head lowered count error against the year-fitted offset, by 0.82 to 0.91 passages per query. The head pretrained on Jev's counts lowered it by 0.91 [0.11, 1.74] and was among the heads that kept F1 and answerability within the pre-registered tolerances ([tables/teacher58.md](tables/teacher58.md)).

### 3.4 Transfer to 13 unseen BEIR collections

On 13 BEIR collections that DecisionRanker never saw in training, refitting its one offset on 14 labelled questions per collection beats the best fixed list length by +0.167 F1 [0.125, 0.210] and the unadapted TREC calibration by +0.062 [0.031, 0.093] (Table 4). The candidate-aware head lowers count error by 0.049 [0.029, 0.072] and raises F1 by 0.009 [0.001, 0.016] ([unseen/head_transfer.json](unseen/head_transfer.json)). The teacher-pretrained head, chosen on validation questions, gives the best F1 and count error. Per-collection results are in [results.pdf](results.pdf).

**Table 4.** Pooled over 621 held-out questions from 13 BEIR collections. Sources: [unseen/metrics.json](unseen/metrics.json) and [unseen/adapt.json](unseen/adapt.json).

| Policy                                                         | F1 of returned set | Count error |
| -------------------------------------------------------------- | -----------------: | ----------: |
| Best fixed list length (no model)                              |              0.407 |           – |
| DecisionRanker, TREC calibration, no adaptation                |              0.512 |        2.27 |
| DecisionRanker, offset refitted on 14 labelled questions       |              0.574 |        1.32 |
| DecisionRanker, teacher-pretrained head (chosen on validation) |          **0.585** |    **1.27** |
| Perfect knowledge of the answers (upper bound)                 |              0.822 |           – |

### 3.5 Additional experiments

Table 5 lists further experiments that support the design: reranking more candidates, bi-encoders as first-stage retrievers, label budget, count students and speed.

**Table 5.** Additional experiments.

| Experiment                                        | Result                                                                                             | Source                                                                                   |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Bi-encoders as first-stage retrievers             | Recall@100 over BM25: +0.163 on MS MARCO dev, +0.174 on DL19, +0.171 on DL20                       | [part1/REPORT.md](part1/REPORT.md), Section 5.5                                          |
| Rerank more candidates (BEIR, top 100 vs. top 30) | nDCG@10 0.455 → 0.494 (+0.039 [0.027, 0.052]); MRR@10 0.564 → 0.603                                | [unseen/depth_compare.json](unseen/depth_compare.json)                                   |
| Rerank more candidates (TREC DL, 20 → 100)        | nDCG@10 0.633 → 0.743; MRR@10 0.823 → 0.871                                                        | [depth/depth_replay.json](depth/depth_replay.json)                                       |
| Depth and head together (chosen on validation)    | +0.026 F1 [0.006, 0.047] on held-out BEIR questions                                                | [unseen/depth_compare.json](unseen/depth_compare.json)                                   |
| Choosing the length, beyond abstaining            | +0.020 F1 [0.008, 0.033] over a fixed length with the same abstentions                             | [unseen/abstain_fixed.json](unseen/abstain_fixed.json)                                   |
| More labels per collection (64 instead of 14)     | +0.019 F1 [0.003, 0.035] on 11 collections                                                         | [unseen/adapt2.json](unseen/adapt2.json)                                                 |
| Count students distilled from the LLM teachers    | imitation error 0.028 vs. 0.227 when trained on labels; DL21 count error 8.84 vs. 9.74             | [tables/students.md](tables/students.md)                                                 |
| Speed                                             | the head adds 27 ms per query on a laptop CPU; the reranker scores 100 candidates in 168 ms (A100) | [model/README.md](model/README.md), [tables/latency_a100.json](tables/latency_a100.json) |

### 3.6 The answer engine

The released model runs a search page over a help centre we wrote and three BEIR collections (SciFact, NFCorpus and FiQA) on a laptop CPU. Refitting only the offset on 14 labelled help-centre questions raises the mean F1 on 10 held-out questions from 0.71 to 0.82, and all 8 answerable held-out questions are answered correctly. A fresh download of the released weights reproduces all 20 held-out decisions ([answer_engine/outputs.json](answer_engine/outputs.json)). Screenshots from four collections are in [inference/README.md](../inference/README.md#screenshots), and the model card is [model/README.md](model/README.md).

## 4. Files

`.md` files are readable tables, `.json` files hold the same numbers for scripts, and the `.py` files in `unseen/` and `depth/` recompute their JSON. `build_pdf.py` rebuilds [results.pdf](results.pdf). The design studies that shaped the final model (Phase 1, the Phase 2 candidates, learned ranking and diversity) are in `tables/` and `diversity/`, collected in Appendix A of results.pdf; the paper's Appendix C lists every variant.

**Table 6.** Folder contents.

| Folder                           | Open first                                         | Contents                                                          |
| -------------------------------- | -------------------------------------------------- | ----------------------------------------------------------------- |
| [part1/](part1/)                 | [REPORT.md](part1/REPORT.md)                       | Part I report, results and figures                                |
| [locked_test/](locked_test/)     | [locked_results.md](locked_test/locked_results.md) | The single locked test, with its hash manifest                    |
| [tables/](tables/)               | [vs_platt.md](tables/vs_platt.md)                  | Part I controls, Part II comparisons, teachers, development years |
| [unseen/](unseen/)               | [metrics.json](unseen/metrics.json)                | Transfer to 13 unseen BEIR collections                            |
| [depth/](depth/)                 | [depth_replay.json](depth/depth_replay.json)       | Candidate depth: 20, 50 or 100 BM25 candidates                    |
| [model/](model/)                 | [README.md](model/README.md)                       | Model card, calibration constants, live checks                    |
| [answer_engine/](answer_engine/) | [outputs.json](answer_engine/outputs.json)         | The released model's decisions on the help centre                 |
| [diversity/](diversity/)         | [results.md](diversity/results.md)                 | Diversity study and its plan                                      |
