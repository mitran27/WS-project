# Candidate-Aware Passage Reranking

CS 6913 Web Search Engines · Fall 2026 · Project 16, Comparing Cross-Encoders and Bi-Encoders for Ranking

Mitran Ramesh Kumar and Sanchusri Kavitha Babu

Our main experiment is a **Jev-style System One passage reranker with a new relevance head**. We will test whether a passage's relevance prediction improves when the model can use the other passages retrieved for the same query. The bi-encoder and cross-encoder provide reference baselines.

## Reference architectures and checkpoint

| Reference | Design to borrow |
| --- | --- |
| [TypeSafe Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) | Use a typed relevance decision with a probability for each passage. TypeSafe names RLCD in its announcement and leaves the reward and optimizer unspecified there. |
| [Laya English](https://huggingface.co/convaiinnovations/laya) | **Primary checkpoint.** Start from its decision-trained bidirectional ModernBERT-large backbone, replace the original option-marker head, and keep Laya's one-pass decision design. |
| [Together AI Tev1-0.8B-experimental](https://huggingface.co/togethercomputer/Tev1-0.8B-experimental) | Optional causal-backbone comparison. Tev1 was supervised to select an option with Qwen's next-token head. Read the last prompt token if adapting this backbone. The model card says its fine-tuned weight license is being finalized. |
| [Cloudflare Clef](https://blog.cloudflare.com/clef-decision-models/) | Use its separation between the backbone and task-specific head as a reference for training a frozen backbone first and optionally adding low-rank adapters. |

Pin the Laya revision and verify that its published weights expose the decision-trained backbone states locally. Laya's published English checkpoint combines a roughly 395M-parameter backbone with a dedicated head, for roughly 421M total. Its size and bidirectional encoder favor it for our first course-hardware pilot. Passage ranking quality remains an empirical question. If loading the Laya backbone fails, use [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) in both main variants as a general-pretraining fallback. A run with unadapted ModernBERT-large and the same new head can separately test the value of Laya's decision pretraining. [Laya architecture and training card](https://huggingface.co/convaiinnovations/laya/blob/1c5edc17a7acd8701df6fc341c0d179f1c62c982/README.md)

## 1. Build the dataset

- Index the course-provided one-million-passage MS MARCO subset with BM25. Preserve the original passage IDs. Cache the top 100 per query with query ID, passage ID, BM25 score, rank, and judgment status.
- Use MS MARCO training queries for model fitting. Reserve disjoint query subsets from training for model selection and calibration. Hold out official MS MARCO development and TREC DL 2019/2020 for reporting. Check query-ID and normalized-text overlap. [MS MARCO passage ranking](https://github.com/microsoft/MSMARCO-Passage-Ranking) · [TREC DL 2019](https://github.com/microsoft/msmarco/blob/master/TREC-Deep-Learning-2019.md) · [TREC DL 2020](https://github.com/microsoft/msmarco/blob/master/TREC-Deep-Learning-2020.md)
- For the supervised pilot, take up to 32 candidates per training query, retaining retrieved judged positives and sampling high-ranked hard negatives. Flag unjudged candidates used as proxy negatives and retain judgment status throughout. Skip training groups with no retrieved positive for the first run and report their frequency. Evaluate on the original top 100 with no inserted positives.
- Report corpus coverage, Recall@100, and the ranking ceiling obtained by sorting retrieved passages by their judgments. Report how many judged positive and negative pairs support calibration. Sparse MS MARCO judgments may provide too few explicit negatives for reliable calibration, so emphasize judged TREC pairs and report the MS MARCO sample size.

## 2. Build the transformer and relevance head

![Overview of the pointwise and candidate-aware rerankers](docs/architecture.svg)

![Laya transformer backbone, candidate attention, and relevance head](docs/transformer-head.svg)

1. Format each query–passage pair with Laya's ModernBERT tokenizer and read the final hidden state of the initial classification token. Start with a 256-token budget and preserve the query when truncating the passage. Joint encoding lets query and passage tokens interact before pooling. [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085)
2. Project the N pooled passage vectors to width 256. The pointwise variant applies layer normalization and scores each vector independently. The candidate-aware variant adds one pre-normalized transformer block with four attention heads and a width-1,024 feed-forward layer before the shared final normalization. Use residual connections, mask padding, and omit candidate position embeddings and BM25 rank features. Start with one block as a pilot setting. If attention helps, add a parameter-matched pointwise feed-forward control to check whether the gain comes from candidate interaction or extra capacity. [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html) · [SetRank](https://arxiv.org/abs/1912.05891) · [Groupwise Scoring Functions](https://research.google/pubs/learning-groupwise-scoring-functions-using-deep-neural-networks/)
3. Apply the same head design in both variants. A linear layer maps each 256-dimensional vector to a scalar logit. A sigmoid yields P(relevant) for that passage. Rank by logit or probability, which induce the same order. Keep the graded head as a follow-up if graded training labels become available.

## 3. Train the supervised models

Freeze the backbone and cache its pooled vectors for the pilot. Train the projection and relevance head for both variants, and train the additional attention block for the candidate-aware model. Use binary cross-entropy on labeled pairs and flagged proxy negatives, averaging across query groups and excluding padding. Train on the same sampled groups and use matching seeds and checkpoint selection. Select by validation MRR@10 and track Brier score where judged negatives are available.

If resources allow, repeat the matched comparison with LoRA on the backbone and assess whether the added cost helps. Fit a monotonic logistic calibrator on disjoint judged calibration pairs where both classes are present. A positive slope preserves ranking and an intercept can correct a shift from negative sampling. Report raw and calibrated Brier scores, reliability plots, and counts per bin. If held-out calibration labels are too sparse, report the raw probabilities with judgment coverage. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)

## 4. Compare supervised ranking with an optional RL experiment

Choose BCE plus a RankNet-style pairwise loss as the first ranking enhancement. It uses available judgments directly and avoids sampling rankings during optimization. Keep BCE as the probability objective. Laya documents noisy logits and proper scoring rewards for its RLCD variant. Our optional ranking-reward policy instead targets top-10 ordering, and its reward alone gives no calibration guarantee. [RankNet](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/) · [Laya training card](https://huggingface.co/convaiinnovations/laya/blob/1c5edc17a7acd8701df6fc341c0d179f1c62c982/README.md)

Use the supervised candidate-aware checkpoint as the initialization. Treat each query and candidate set as one episode. Sample a top-10 ranking sequentially without replacement using a Plackett–Luce policy over the logits. Compute a binary nDCG@10 reward from training judgments, using unjudged passages as zero gain for this reward and documenting the resulting judgment bias. Skip groups without a judged positive.

Start with REINFORCE, using the greedy ranking's reward as a baseline. Freeze the backbone and update the candidate block and head. Retain the supervised BCE loss during this stage to anchor the logits to passage-level labels. Tune the reward weight on validation and evaluate with a deterministic sort. [Plackett–Luce ranking optimization](https://arxiv.org/abs/2105.00855) Brier score measures probability quality on judged pairs, so track it separately from the ranking reward.

Compare BCE-only, BCE plus a supervised pairwise ranking loss, and BCE plus the RL objective from the same initialization and with the same training groups and update budget. This tests whether optimizing sampled rankings adds value beyond supervised ranking. Evaluate each variant before and after calibration.

## 5. Run the evaluation

| Question | Comparison and measures |
| --- | --- |
| Does candidate context help? | Pointwise vs. candidate-aware with matched supervised training. Report paired changes in MS MARCO MRR@10, TREC nDCG@10/100, MAP, and judged-pair Brier score. |
| Does RL help? | Compare the three candidate-aware training objectives. Report ranking metrics, Brier score, and reliability plots on the same pairs. |
| How does the system compare to standard rankers? | Run BM25, [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) as the bi-encoder, and [MS MARCO MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) as the cross-encoder on identical BM25 pools. Separately compare BM25 and dense first-stage retrieval using Recall@100. |
| Does it transfer and remain stable? | Evaluate one held-out FreshStack domain with its official metrics. Shuffle candidates and compare scores by passage ID. Vary candidate depth and add distractors. [FreshStack](https://fresh-stack.github.io/) |

For TREC passage MAP and judged-pair calibration, treat grades 2 and 3 as relevant. Retain the original grades for nDCG and report judged-pair counts and coverage. [NIST TREC 2019 passage judgments](https://trec.nist.gov/data/deep2019.html) · [TREC 2020 overview](https://arxiv.org/abs/2102.07662)

Report latency and peak GPU memory with the same hardware, batch settings, and candidate depth. Record indexing time separately. Use paired bootstrap intervals over queries for the main ranking comparisons. If testing a return threshold or abstention, choose the threshold on validation and report how coverage and accuracy change together.

## Milestones and ownership

1. Build the BM25 candidate cache and verify Laya hidden-state extraction. Run a small held-out comparison with MRR@10, reranking latency, and Brier score where both judged classes are available. Verify shuffle invariance by passage ID.
2. Complete the matched supervised runs and core baselines. Test the pairwise loss and FreshStack transfer. Run the optional policy-gradient trial after these results are available.
3. Package reproducible commands, pinned model revisions, configurations, seeds, result tables, calibration plots, and the final report. Keep course data and model weights outside the repository.

- **Mitran** confirms course data paths and query splits, adapts the Laya backbone, and builds the relevance head and candidate-attention module.
- **Sanchusri** builds the BM25 candidate cache and evaluation harness, then implements the bi-encoder and cross-encoder baselines.
- **Both** agree on candidate and run-file formats, run the pilot, and analyze the results.
