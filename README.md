# Comparing Cross-Encoders and Bi-Encoders for Ranking

CS 6913 Web Search Engines · Fall 2026 · Project 16

Mitran Ramesh Kumar and Sanchusri Kavitha Babu

We will compare passage ranking quality, inference cost, and relevance calibration. Our main research question is whether a pretrained System One decision model can improve on its pointwise counterpart by attending across passages retrieved for the same query.

## Experiment plan

| Run | Candidate source | Purpose |
| --- | --- | --- |
| BM25 | BM25 top 100 | Establish a lexical baseline and measure candidate coverage |
| Bi-encoder retrieval | Dense search over the course corpus | Measure first-stage Recall@100 and retrieval latency |
| Bi-encoder reranking | Shared BM25 top 100 | Measure dense scoring on a fixed candidate pool |
| Cross-encoder reranking | Shared BM25 top 100 | Establish a pretrained joint-scoring baseline |
| Pointwise System One | Shared BM25 top 100 | Establish the matched decision-model baseline |
| Candidate-aware System One | Shared BM25 top 100 | Test the effect of attention across candidates |

The decision models will share the query-passage encoder, decision head, training examples, and evaluation pool. The candidate-aware model will add masked self-attention without position embeddings. Use an independent relevance distribution per passage so a query can have any number of relevant candidates. Verify that permuting the inputs preserves the corresponding passage scores at inference. Rank by relevance probability for binary labels and expected grade when the head supports graded labels.

## Milestones

1. **Prepare the data and evaluator.** Use the course-provided one-million-passage MS MARCO subset, training judgments, and retrieved hard negatives. Keep training, calibration, and evaluation queries disjoint. Cache BM25 candidate IDs once per split. For each benchmark, report how many judged relevant passages are present in the corpus and how many are retrieved in the pool. Record the treatment of unjudged passages and the relevance threshold used for binary metrics.
2. **Run the baselines.** Select and record pretrained checkpoints. Smoke-test the data and scoring pipeline on a small query set before running the full baselines. Evaluate on MS MARCO development queries and TREC Deep Learning 2019 and 2020. Report MAP, MRR@10, nDCG@10/100, and retrieval Recall@100 where applicable. Record hardware, batch size, and candidate count for latency and peak GPU memory. Separate indexing time from query-time latency.
3. **Train the matched decision models.** Start with supervised relevance loss. Fit any post-hoc calibrator on held-out validation queries and report raw and calibrated Brier scores and reliability plots on judged evaluation pairs. For graded judgments, document the binary relevance cutoff used for calibration. Compare per-query ranking changes for the matched models and log seeds, checkpoints, and configurations.
4. **Test transfer and robustness.** Run one FreshStack technical domain using its official metrics and keep external sets out of fine-tuning and calibration. If time permits, vary candidate depth and distractors, measure thresholding and abstention using validation-selected thresholds, and explore BRIGHT, NevIR, a BEIR collection, or RLCD-style training.
5. **Package results.** Deliver reproducible data preparation and evaluation commands, saved experiment configurations, result tables, calibration plots, and the final report. Keep course data and model checkpoints outside the repository.

## Ownership and first work items

- **Mitran:** confirm course data paths and query splits, locate the System One checkpoint, and build the pointwise adapter.
- **Sanchusri:** build the BM25 candidate cache and evaluation harness, then wire up dense retrieval and cross-encoder scoring.
- **Both:** agree on candidate and run-file formats, choose pretrained checkpoints, and run a small end-to-end experiment before training the full models.
