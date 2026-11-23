# Comparing Cross-Encoders and Bi-Encoders for Ranking

CS 6913 Web Search Engines · Fall 2026 · Project 16

Mitran Ramesh Kumar and Sanchusri Kavitha Babu

Our main experiment is a **Jev-style System One passage reranker with a new relevance head**. We will test whether a passage's relevance prediction improves when the model can use the other passages retrieved for the same query. The bi-encoder and cross-encoder provide reference baselines.

## Model

![Jev-style pointwise and candidate-aware passage reranker architecture](docs/architecture.svg)

BM25 retrieves candidates. A pretrained System One checkpoint encodes each query–passage pair. The pointwise model sends each pair representation directly to a new shared relevance head. The candidate-aware model first passes the representations through self-attention across the candidate set, masking padding and omitting candidate position embeddings.

The head outputs a separate relevance distribution for each passage, allowing several passages or none to be relevant. Rank by the predicted probability of relevance for binary labels or by expected relevance grade if graded supervision is available. Start with the decision-trained ModernBERT backbone from [Laya English](https://huggingface.co/convaiinnovations/laya). Verify hidden-state access and hardware fit in the pilot. Tev1-0.8B is an optional causal-backbone comparison. [TypeSafe AI's Jev announcement](https://typesafe.ai/blog/introducing-system-one-models-and-jev)

### Transformer and relevance head

![Transformer blocks, candidate attention, and per-passage relevance head](docs/transformer-head.svg)

The diagram shows the proposed binary implementation. Each tokenized query–passage pair runs through the checkpoint's transformer stack and is pooled into one vector. Use the checkpoint's token attention mask and choose a compatible pooling rule once the checkpoint is selected. Candidate attention operates on the pooled vectors, with padding masked and no candidate position embeddings. In both variants, a new linear projection produces one logit per passage and a sigmoid gives its relevance probability. Train on the logits with binary cross-entropy. The head shares parameters across passages within each model, and both variants use the same head design.

## Training

The [implementation plan](docs/training-plan.md) specifies the dataset splits, Laya checkpoint, transformer and head settings, and supervised and reinforcement learning objectives.

1. Use the course-provided one-million-passage MS MARCO corpus. Cache BM25 candidates by query and build training groups from judged positives and retrieved hard negatives. Track positive passages missing from the corpus or candidate pool. Document how unjudged candidates are sampled as negatives and keep them out of calibration targets.
2. Train the pointwise and candidate-aware versions from the same checkpoint with the same examples, relevance head, and encoder freeze or fine-tuning schedule. Start with a frozen encoder and binary cross-entropy on MS MARCO labels. If the initial runs justify tuning the encoder, use a matched schedule for both versions.
3. Keep training, validation, and final evaluation queries disjoint. Select checkpoints on validation queries and fit any post-hoc calibration there. Record model revisions, seeds, and configurations. Test a supervised pairwise ranking loss next. Run the optional ranking-reward RL comparison after the supervised runs.

## Testing

- **Core evaluation.** Rerank identical BM25 top-100 pools for MS MARCO development and TREC Deep Learning 2019/2020. Report corpus and candidate-pool coverage of judged relevant passages. Record the treatment of unjudged passages for each metric.
- **Ranking.** Report MRR@10 on MS MARCO and MAP and nDCG@10/100 where applicable. Use graded TREC judgments for nDCG even when the model was trained with binary labels. Compare paired per-query changes for the two System One variants.
- **Calibration.** Report Brier score and reliability plots on judged pairs before and after validation-fitted calibration. Define the binary relevance cutoff for graded judgments before evaluation.
- **Efficiency and robustness.** Measure per-query latency and peak GPU memory with matched hardware and batch settings. Separate indexing from query-time latency. Shuffle candidates and verify that scores follow their passage IDs within numerical tolerance. Add or remove distractors and measure the effect on the ranking and probabilities.
- **Transfer and decision policies.** Evaluate one held-out FreshStack domain with its official metrics. If time permits, test validation-selected probability thresholds for adaptive result counts and abstention. BRIGHT, NevIR, and a BEIR collection are optional transfer experiments.

## Comparisons

| Comparison | Candidate source | What it measures |
| --- | --- | --- |
| Pointwise vs. candidate-aware System One | Shared BM25 top 100 | Effect of candidate attention on ranking, calibration, and cost |
| Both System One variants vs. BM25, bi-encoder, and cross-encoder reranking | Shared BM25 top 100 | Performance against standard ranking baselines |
| Dense first-stage retrieval vs. BM25 | Each retriever's top 100 from the same corpus | Recall@100 and query-time retrieval latency |

## Milestones

1. Produce a small held-out MS MARCO comparison of the two System One variants with MRR@10, Brier score, and reranking latency.
2. Run the full core evaluation and reference baselines, then test transfer on FreshStack.
3. Package reproducible commands, configurations, result tables, calibration plots, and the final report. Keep course data and model checkpoints outside the repository.

## Ownership and first work items

- **Mitran:** confirm course data paths and query splits, locate the System One checkpoint, and build the pointwise adapter.
- **Sanchusri:** build the BM25 candidate cache and evaluation harness, then wire up dense retrieval and cross-encoder scoring.
- **Both:** agree on candidate and run-file formats, choose pretrained checkpoints, and run a small end-to-end experiment before training the full models.
