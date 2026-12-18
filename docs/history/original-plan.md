> Historical: this is the project plan as of 23 Nov 2026 (commit 7746886). The final system is DecisionRanker; see `../README.md` and the report.

# Candidate-Aware Passage Reranking

CS 6913 Web Search Engines · Fall 2026 · Project 16, Comparing Cross-Encoders and Bi-Encoders for Ranking

Mitran Ramesh Kumar and Sanchusri Kavitha Babu

Our main experiment is a **Jev-style System One passage reranker with a new relevance head**. We will test whether a passage's relevance prediction improves when the model can use the other passages retrieved for the same query. The bi-encoder and cross-encoder provide reference baselines.

## Reference architectures and checkpoint

| Reference                                                                                           | Design to borrow                                                                                                                                                                                                                      |
| --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [TypeSafe Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)                       | Use a typed relevance decision with a probability for each passage. TypeSafe names RLCD in its announcement and leaves the reward and optimizer unspecified there.                                                                    |
| [Laya English](https://huggingface.co/convaiinnovations/laya)                                        | **Primary checkpoint.** Start from its decision-trained bidirectional ModernBERT-large backbone, replace the original option-marker head, and keep Laya's one-pass decision design.                                             |
| [Together AI Tev1-0.8B-experimental](https://huggingface.co/togethercomputer/Tev1-0.8B-experimental) | Optional causal-backbone comparison. Tev1 was supervised to select an option with Qwen's next-token head. Read the last prompt token if adapting this backbone. The model card says its fine-tuned weight license is being finalized. |
| [Cloudflare Clef](https://blog.cloudflare.com/clef-decision-models/)                                 | Use its separation between the backbone and task-specific head as a reference for training a frozen backbone first and optionally adding low-rank adapters.                                                                           |

Pin the Laya revision and verify that its published weights expose the decision-trained backbone states locally. Laya's published English checkpoint combines a roughly 395M-parameter backbone with a dedicated head, for roughly 421M total. Its size and bidirectional encoder favor it for our first course-hardware pilot. Passage ranking quality remains an empirical question. If loading the Laya backbone fails, use [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) in both main variants as a general-pretraining fallback. A run with unadapted ModernBERT-large and the same new head can separately test the value of Laya's decision pretraining. [Laya architecture and training card](https://huggingface.co/convaiinnovations/laya/blob/1c5edc17a7acd8701df6fc341c0d179f1c62c982/README.md)

## 1. Build the dataset

- Index the course-provided one-million-passage MS MARCO subset with BM25. Preserve the original passage IDs. Cache the top 100 per query with query ID, passage ID, BM25 score, rank, and judgment status.
- Use MS MARCO training queries for model fitting. Reserve disjoint query subsets from training for model selection and calibration. Hold out official MS MARCO development and TREC DL 2019/2020 for reporting. Check query-ID and normalized-text overlap. [MS MARCO passage ranking](https://github.com/microsoft/MSMARCO-Passage-Ranking) · [TREC DL 2019](https://github.com/microsoft/msmarco/blob/master/TREC-Deep-Learning-2019.md) · [TREC DL 2020](https://github.com/microsoft/msmarco/blob/master/TREC-Deep-Learning-2020.md)
- For the supervised pilot, take up to 32 candidates per training query, retaining retrieved judged positives and sampling high-ranked hard negatives. Flag unjudged candidates used as proxy negatives and retain judgment status throughout. Skip training groups with no retrieved positive for the first run and report their frequency. Evaluate on the original top 100 with no inserted positives.
- Report corpus coverage, Recall@100, and the ranking ceiling obtained by sorting retrieved passages by their judgments. Report how many judged positive and negative pairs support calibration. Sparse MS MARCO judgments may provide too few explicit negatives for reliable calibration, so emphasize judged TREC pairs and report the MS MARCO sample size.

## 2. Build the transformer and relevance head

![Overview of the pointwise and candidate-aware rerankers](../architecture.svg)

![Laya transformer backbone, candidate attention, and relevance head](../transformer-head.svg)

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

| Question                                         | Comparison and measures                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Does candidate context help?                     | Pointwise vs. candidate-aware with matched supervised training. Report paired changes in MS MARCO MRR@10, TREC nDCG@10/100, MAP, and judged-pair Brier score.                                                                                                                                                 |
| Does RL help?                                    | Compare the three candidate-aware training objectives. Report ranking metrics, Brier score, and reliability plots on the same pairs.                                                                                                                                                                          |
| How does the system compare to standard rankers? | Run BM25, [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) as the bi-encoder, and [MS MARCO MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) as the cross-encoder on identical BM25 pools. Separately compare BM25 and dense first-stage retrieval using Recall@100. |
| Does it transfer and remain stable?              | Evaluate one held-out FreshStack domain with its official metrics. Shuffle candidates and compare scores by passage ID. Vary candidate depth and add distractors. [FreshStack](https://fresh-stack.github.io/)                                                                                                 |

For TREC passage MAP and judged-pair calibration, treat grades 2 and 3 as relevant. Retain the original grades for nDCG and report judged-pair counts and coverage. [NIST TREC 2019 passage judgments](https://trec.nist.gov/data/deep2019.html) · [TREC 2020 overview](https://arxiv.org/abs/2102.07662)

Report latency and peak GPU memory with the same hardware, batch settings, and candidate depth. Record indexing time separately. Use paired bootstrap intervals over queries for the main ranking comparisons. If testing a return threshold or abstention, choose the threshold on validation and report how coverage and accuracy change together.

## Fallback project

[`baseline/`](../../baseline/README.md) is the original Project 16 done on its own. It compares four pretrained bi-encoders and five cross-encoders on MS MARCO and TREC DL, then tests transfer to BEIR, BRIGHT, FreshStack and NevIR. If the main project fails at any stage, the baseline study is a complete deliverable by itself. Its best score on every collection, listed in [`baseline/RESULTS.md`](../../baseline/RESULTS.md), is the bar the candidate-aware model must beat. All findings so far are in [`findings.md`](../../findings.md).

## Code architecture

The `rerank` package in `src/rerank/` implements Sections 1–5 as separate stages. Each stage reads the files written by the stage before it. Everything generated goes under `work/`, and course data stays in `data/`. Both folders are git-ignored.

```text
BM25 index ─► splits ─► candidates (top 100) ─► training groups (32) ─► frozen-backbone feature cache
                                                                              │
          run files + score tables ◄── predict ◄── trained head ◄── train ◄───┘
                     │
          evaluate · calibrate · stability · baselines (same BM25 pools)
```

| Stage                                                                               | Module                 | Output in `work/`                                               |
| ----------------------------------------------------------------------------------- | ---------------------- | ----------------------------------------------------------------- |
| BM25 index and retrieval (k1 1.2, b 0.75, assignment tokenizer)                     | `data/bm25.py`       | `index/`, `candidates/<split>.tsv`                            |
| Train/val/calib query splits, corpus-coverage filter, ID and text overlap removal   | `data/splits.py`     | `splits/*.qids`, `splits/stats.json`                          |
| Training groups: retrieved positives plus sampled hard negatives                    | `data/groups.py`     | `candidates/train.groups.tsv` + stats                           |
| Laya backbone loading, `[CLS] q [SEP] p [SEP]` encoding with the query kept whole | `models/backbone.py` | n/a                                                               |
| Frozen-backbone `[CLS]` vector cache (float16)                                    | `features.py`        | `features/<backbone>/<split>/`                                  |
| Pointwise, candidate-attention, and parameter-matched FFN-control heads             | `models/head.py`     | n/a                                                               |
| BCE, RankNet, Plackett–Luce REINFORCE with greedy baseline                         | `train/losses.py`    | n/a                                                               |
| Matched training, validation MRR@10 checkpoint selection, prediction                | `train/trainer.py`   | `models/<variant>-<objective>-s<seed>/`, `runs/`, `scores/` |
| Positive-slope Platt calibration                                                    | `train/calibrate.py` | `models/*/calibrator.*.json`, `results/calibration.*.json`    |
| trec_eval-compatible metrics, Brier, reliability, paired bootstrap                  | `eval/metrics.py`    | `results/metrics.<split>.json`                                  |
| Shuffle and candidate-depth stability                                               | `eval/stability.py`  | printed JSON                                                      |
| BGE bi-encoder, MiniLM cross-encoder, live end-to-end model, latency and memory     | `systems.py`         | `runs/`, `results/timings/`                                   |

**File contracts.** Candidate files are the shared format between the two of us. Each is a TSV with the header `qid pid rank bm25 grade`, rows grouped by query in BM25 order, and `grade = -1` for unjudged passages. That `-1` grade is the proxy-negative flag every later stage reads. Run files use the six-column TREC format.

**Laya loading.** At the pinned revision, `model.safetensors` stores the ModernBERT-large backbone under `encoder.` (170 tensors) next to Laya's own `head.`, `scorer.`, `act_head.`, `type_emb`, and `temperature` tensors. The loader builds `ModernBertModel` from `encoder/config.json` and copies in only the `encoder.` tensors. Loading fails if any backbone tensor is missing. The key names, shapes, and tokenizer special tokens were checked against the published checkpoint header. A full-weight forward pass has not been run yet; it is part of milestone 1.

**Design choices made in code.**

- The candidate head uses no position embeddings or BM25 features. The model is therefore permutation-equivariant, and the tests check this.
- Training groups hold 32 candidates, while evaluation pools hold 100. `rerank stability` reports metrics at several pool depths to measure the effect.
- The head's bias starts at the training positive rate.
- `--init` together with `--freeze-projection` continues training from one supervised checkpoint, so BCE, RankNet, and RL get the same initialization and update budget.

**Not yet implemented.** FreshStack transfer, the distractor test, LoRA on the backbone, dense first-stage retrieval for Recall@100, and the Tev1 causal-backbone option.

### Running the code

```bash
uv venv --python 3.12 && uv pip install -e '.[baseline]'
ln -s /path/to/course/ms_marco data        # collection_subset.tsv, queries/qrels for dev and DL19/20
# add queries.train.tsv and qrels.train.tsv from the MS MARCO passage ranking release to data/

rerank index && rerank splits && rerank retrieve all && rerank groups
rerank encode train val calib dev dl19 dl20         # one backbone pass, all heads reuse it
rerank train pointwise --seed 13 && rerank train candidate --seed 13 && rerank train ffn_control --seed 13
C=work/models/candidate-bce-s13/best.pt
for obj in bce ranknet rl; do rerank train candidate --objective $obj --init $C --freeze-projection --steps 1000; done
rerank predict $C dev dl19 dl20
rerank calibrate $C --fit calib --apply dl19 dl20   # needs judged pairs of both classes in the fit split
rerank evaluate dl19 work/runs/*.dl19.run --baseline work/runs/pointwise-bce-s13.dl19.run
rerank baseline minilm dev dl19 dl20 && rerank baseline bge dev dl19 dl20
rerank live $C dl19                                 # end-to-end latency and memory
rerank stability $C dl19
```

All settings are in `configs/pilot.toml`. Set `RERANK_DEVICE` to force `cuda`, `mps`, or `cpu`. MS MARCO training queries have almost no judged negatives. `rerank calibrate --fit calib` therefore refuses to fit when one class is missing. In that case, either fit on one TREC year and report on the other, or report raw probabilities with judgment coverage as Section 3 describes.

## Milestones and ownership

1. Complete the matched supervised runs and core baselines. Test the pairwise loss and FreshStack transfer. Run the optional policy-gradient trial after these results are available.
3. Package reproducible commands, pinned model revisions, configurations, seeds, result tables, calibration plots, and the final report. Keep course data and model weights outside the repository.

- **Mitran** confirms course data paths and query splits, adapts the Laya backbone, and builds the relevance head and candidate-attention module.
- **Sanchusri** builds the BM25 candidate cache and evaluation harness, then implements the bi-encoder and cross-encoder baselines.
- **Both** agree on candidate and run-file formats, run the pilot, and analyze the results.
