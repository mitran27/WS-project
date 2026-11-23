# Jev-style reranker implementation plan

The main comparison is between a pointwise System One reranker and the same model with attention across candidates. Both versions replace the checkpoint's decision readout with a passage relevance head. A separate experiment tests whether ranking-reward fine-tuning improves the candidate-aware model.

## Reference architectures and checkpoint

| Reference | Design to borrow |
| --- | --- |
| [TypeSafe Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) | Use a typed relevance decision with a probability for each passage. TypeSafe names RLCD in its announcement and leaves the reward and optimizer unspecified there. |
| [Laya](https://github.com/NandhaKishorM/laya) and its [ModernBERT architecture](https://laya.studio/learn/modernbert) | Use the separation between a transformer backbone and a dedicated decision head. Laya's marker-based scoring provides a reference for reading out a specific decision position. |
| [Together AI Tev1](https://github.com/togethercomputer/tev1) | Start with the open-weight [Tev1-0.8B-experimental checkpoint](https://huggingface.co/togethercomputer/Tev1-0.8B-experimental). It already has decision-task fine-tuning, and the smaller checkpoint makes the first experiments practical. |
| [Cloudflare Clef](https://blog.cloudflare.com/clef-decision-models/) | Use its separation between the backbone and task-specific head as a reference for training a frozen backbone first and optionally adding low-rank adapters. |

Pin the Tev1 revision and verify that it exposes final hidden states. Use that same revision in both main variants. If the checkpoint cannot run on the course hardware, switch both variants to [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) and document that this fallback starts from a general encoder.

## 1. Build the dataset

- Index the course-provided one-million-passage MS MARCO subset with BM25. Preserve the original passage IDs. Cache the top 100 per query with query ID, passage ID, BM25 score, rank, and judgment status.
- Use MS MARCO training queries for model fitting. Reserve disjoint query subsets from training for model selection and calibration. Hold out official MS MARCO development and TREC DL 2019/2020 for reporting. Check query-ID and normalized-text overlap. [MS MARCO passage ranking](https://github.com/microsoft/MSMARCO-Passage-Ranking) · [TREC DL 2019](https://github.com/microsoft/msmarco/blob/master/TREC-Deep-Learning-2019.md) · [TREC DL 2020](https://github.com/microsoft/msmarco/blob/master/TREC-Deep-Learning-2020.md)
- For the supervised pilot, take up to 32 candidates per training query, retaining retrieved judged positives and sampling high-ranked hard negatives. Flag unjudged candidates used as proxy negatives and retain judgment status throughout. Skip training groups with no retrieved positive for the first run and report their frequency. Evaluate on the original top 100 with no inserted positives.
- Report corpus coverage, Recall@100, and the ranking ceiling obtained by sorting retrieved passages by their judgments. Report how many judged positive and negative pairs support calibration. Sparse MS MARCO judgments may provide too few explicit negatives for reliable calibration, so emphasize judged TREC pairs and report the MS MARCO sample size.

## 2. Build the transformer and relevance head

1. Format each query–passage pair independently, ending with a fixed relevance prompt. Start with a 256-token budget, preserving the query and prompt when truncating the passage. Read the last non-padding hidden state from Tev1 at the end of that prompt.
2. Project the N pooled passage vectors to width 256. The pointwise variant applies layer normalization and scores each vector independently. The candidate-aware variant adds one pre-normalized transformer block with four attention heads and a width-1,024 feed-forward layer before the shared final normalization. Use residual connections, mask padding, and omit candidate position embeddings and BM25 rank features.
3. Apply the same head design in both variants. A linear layer maps each 256-dimensional vector to a scalar logit. A sigmoid yields P(relevant) for that passage. Rank by logit or probability, which induce the same order. Keep the graded head as a follow-up if graded training labels become available.

## 3. Train the supervised models

Freeze the backbone and cache its pooled vectors for the pilot. Train the projection and relevance head for both variants, and train the additional attention block for the candidate-aware model. Use binary cross-entropy on labeled pairs and flagged proxy negatives, averaging across query groups and excluding padding. Train on the same sampled groups and use matching seeds and checkpoint selection. Select by validation MRR@10 and track Brier score where judged negatives are available.

If resources allow, repeat the matched comparison with LoRA on the backbone and assess whether the added cost helps. Fit a logistic calibrator on disjoint judged calibration pairs where both classes are present. Report raw probabilities alongside calibrated ones.

## 4. Test an RLCD-inspired ranking objective

Use the supervised candidate-aware checkpoint as the initialization. Treat each query and candidate set as one episode. Sample a top-10 ranking sequentially without replacement using a Plackett–Luce policy over the logits. Compute a binary nDCG@10 reward from training judgments, using unjudged passages as zero gain for this reward and documenting the resulting judgment bias. Skip groups without a judged positive.

Start with REINFORCE, using the greedy ranking's reward as a baseline. Freeze the backbone and update the candidate block and head. Retain the supervised BCE loss during this stage to anchor the logits to passage-level labels. Tune the reward weight on validation and evaluate with a deterministic sort. Brier score measures probability quality on judged pairs, so track it separately from the ranking reward.

Compare BCE-only, BCE plus a supervised pairwise ranking loss, and BCE plus the RL objective from the same initialization and with the same training groups and update budget. This tests whether optimizing sampled rankings adds value beyond supervised ranking. Evaluate each variant before and after calibration.

## 5. Run the evaluation

| Question | Comparison and measures |
| --- | --- |
| Does candidate context help? | Pointwise vs. candidate-aware with matched supervised training. Report paired changes in MS MARCO MRR@10, TREC nDCG@10/100, MAP, and judged-pair Brier score. |
| Does RL help? | Compare the three candidate-aware training objectives. Report ranking metrics, Brier score, and reliability plots on the same pairs. |
| How does the system compare to standard rankers? | Run BM25, a bi-encoder, and a cross-encoder on identical BM25 pools. Separately compare BM25 and dense first-stage retrieval using Recall@100. |
| Does it transfer and remain stable? | Evaluate one held-out FreshStack domain with its official metrics. Shuffle candidates and compare scores by passage ID. Vary candidate depth and add distractors. [FreshStack](https://fresh-stack.github.io/) |

Report latency and peak GPU memory with the same hardware, batch settings, and candidate depth. Use paired bootstrap intervals over queries for the main ranking comparisons. If testing a return threshold or abstention, choose the threshold on validation and report how coverage and accuracy change together.

**First milestone.** Build the candidate cache, run both frozen-backbone models on a small held-out split, and verify that shuffling candidates preserves the scores by passage ID. Deliver one comparison table before starting the RL experiments.
