# Cross-Encoders vs Bi-Encoders: Retrieval Quality and Robustness Across Collections

*NYU CS 6913 Web Search Engines · Project 16 · Phase 0 (baseline study)*  
*Mitran Ramesh Kumar and Sanchusri Kavitha Babu · built 2026-12-15*

## Abstract

We compare transformer bi-encoders and cross-encoders from the literature (22M to 0.6B parameters, trained on MS MARCO only or on broad data) on the standard TREC Deep Learning 2019/2020 passage and document tasks on the full MS MARCO collections, on 13 BEIR collections, and on the reasoning-heavy BRIGHT, the technical FreshStack and the negation test NevIR. Every model reranks exactly the same candidates, so differences come from the encoder alone. We reproduce the published TREC DL figures of three model cards, train our own bi- and cross-encoder on identical data on two backbones (ModernBERT and the Qwen3-0.6B LLM) over three seeds, and test robustness by transfer, rank agreement, query typos and negation.

Cross-encoders win in domain (best vs best: +0.031 dev MRR@10), but the lead does not hold everywhere. Out of domain (best cross-encoder minus best bi-encoder): BEIR +0.011, BRIGHT -0.001, FreshStack -0.045, long documents +0.003, NevIR negation +0.282. A bi-encoder is best on BRIGHT, FreshStack (qwen3-embedding-0.6b); cross-encoders keep the lead on BEIR, long documents, NevIR negation. For both architectures, models trained only on MS MARCO transfer worst (transfer ratio: MS MARCO only bi -0.16; MS MARCO only cross 0.13; broad bi 0.29; broad cross 0.27; §4.3).

## 1. The task and our research questions

> *"In this project, you would compare the retrieval quality of different transformer-based cross-encoders and bi-encoders on standard datasets. These could be either passage or document datasets. You would identify say a handful of encoders in the literature, download the software for them, and then execute them on your data. You could also, if you prefer, focus on training your own encoder, say based on a recent LLM architecture. You could also evaluate to what degree encoders trained on one dataset, say MS MARCO, perform on another dataset, say BEIR or Clueweb09a, and then see which methods are more robust."*

- **RQ1 (quality).** On standard passage and document benchmarks, how much better do cross-encoders rank than bi-encoders when both rerank the same candidates? (§4.1, §4.2)
- **RQ2 (transfer).** How well do encoders trained on MS MARCO perform on other collections, and does the cross-encoder's in-domain lead carry over? (§4.3)
- **RQ3 (robustness).** Which kinds of model are more robust: to new domains, to query typos, to negation? Does the in-domain ranking of models predict their ranking elsewhere? (§4.4)
- **RQ4 (own encoder).** With the backbone and training data held fixed, what is the architecture alone worth, on a BERT-style encoder and on a recent LLM, and is it larger than seed noise? (§4.6)
- **RQ5 (cost and data).** What does each approach cost, and does more of our data improve published models? (§4.7, §4.8)

## 2. Related work

Cross-encoders score a query and passage jointly with full attention; BERT reranking on MS MARCO [1] started the approach, and distilled MiniLM cross-encoders [18] made it cheap. Bi-encoders embed queries and passages separately so passage vectors can be precomputed [2, 3]; contrastive pre-training on broad data (E5 [13], BGE [14]) made them strong zero-shot retrievers. BEIR [4] showed that many dense retrievers trained on MS MARCO [6] fall below BM25 on other domains, while cross-encoders transferred better; Rosa et al. [8] argue cross-encoders are the more robust zero-shot choice. TREC DL [5] gives dense judgments for MS MARCO queries on the full collections. For documents longer than the input limit, Dai and Callan's FirstP and MaxP [7] are the standard baselines. Newer tests probe what BEIR does not: reasoning-intensive queries (BRIGHT [9]), fresh technical corpora (FreshStack [10]), negation (NevIR [11]) and typos (Zhuang and Zuccon [12]). LLM backbones are now used for both roles (Qwen3 Embedding and Reranker [16]; RankGPT [17]), and ModernBERT [15] modernises the encoder. We put these families side by side on identical candidates, which most of these papers do not.

## 3. Encoders

Each family has models trained **only on MS MARCO** and models trained on **broad multi-source data**; the robustness analysis compares the two. All load from the authors' released weights at pinned revisions; each model's scores match its official loader (Spearman 1.000 on TREC DL pairs; Qwen3-Embedding within 2.4e-7 of sentence-transformers, Qwen3-Reranker identical token ids and scores within 2e-5 of the model card's code).

| Key | Model | Type | Params (M) | Training data |
|---|---|---|---|---|
| msmarco-minilm-bi | sentence-transformers/msmarco-MiniLM-L6-cos-v5 | bi | 23 | MS MARCO only |
| bge-small | BAAI/bge-small-en-v1.5 | bi | 33 | broad |
| bge-base | BAAI/bge-base-en-v1.5 | bi | 109 | broad |
| e5-base | intfloat/e5-base-v2 | bi | 109 | broad |
| qwen3-embedding-0.6b | Qwen/Qwen3-Embedding-0.6B | bi | 596 | broad |
| tinybert-ce | cross-encoder/ms-marco-TinyBERT-L2-v2 | cross | 4 | MS MARCO only |
| minilm-l6-ce | cross-encoder/ms-marco-MiniLM-L6-v2 | cross | 23 | MS MARCO only |
| minilm-l12-ce | cross-encoder/ms-marco-MiniLM-L12-v2 | cross | 33 | MS MARCO only |
| bge-reranker-base | BAAI/bge-reranker-base | cross | 278 | broad |
| gte-reranker-modernbert | Alibaba-NLP/gte-reranker-modernbert-base | cross | 149 | broad |
| qwen3-reranker-0.6b | Qwen/Qwen3-Reranker-0.6B | cross | 596 | broad |

## 4. Experimental setup

- **Candidates:** BM25 (k1 1.2, b 0.75) top 100 per query, or the official TREC DL lists; every model reranks exactly those. Bi-encoders are also tested as first-stage retrievers (§4.5).
- **TREC DL, full collections:** passages, the official top-1000 of the 43/54 judged queries of 2019/2020; documents, the official top-100 of 43/45 judged queries, FirstP and MaxP.
- **MS MARCO, course subset:** 1,000 dev queries (MRR@10) and TREC DL 2019/2020 on the 1M-passage subset; this split also trains our own models.
- **Transfer:** 13 BEIR sets (five complete; eight at most 500 seeded queries each), BRIGHT (12 tasks), FreshStack (5 domains, α-nDCG@10), NevIR (pairwise accuracy).
- **Robustness:** transfer ratio, Kendall τ between model rankings, one typo per query, three training seeds.
- **Significance:** paired bootstrap over queries, 95% intervals.
- **Hardware:** Kaggle T4 ×2 for all GPU work (fp16; Qwen models re-run in fp32 on non-finite batches); BM25, scoring and statistics on CPU.

## 5. Results

### 5.1 Reproducing published figures

Reproduction: on TREC DL 2019 (full collection, official top-1000) we measure tinybert-ce 69.84 (card 69.84), minilm-l6-ce 73.57 (card 74.30), minilm-l12-ce 74.29 (card 74.31); the largest difference is 0.73 points, so the pipeline reproduces the published figures.

#### Reproducing the published TREC DL 2019 figures

The official top-1000, queries, judgments and nDCG@10, as in sentence-transformers' evaluation script; a match within a few tenths shows the pipeline (inputs, truncation, scoring, evaluation) is the published one. Differences of that size come from fp16 inference on a T4.

| Model | Model card nDCG@10 | Measured here | Difference |
|---|---|---|---|
| tinybert-ce | 69.84 | 69.84 | -0.00 |
| minilm-l6-ce | 74.30 | 73.57 | -0.73 |
| minilm-l12-ce | 74.31 | 74.29 | -0.02 |

### 5.2 RQ1: standard benchmarks (full MS MARCO collections)

On the standard full-collection TREC DL passage task (97 queries), the best cross-encoder (minilm-l12-ce, nDCG@10 0.745) leads the best bi-encoder (bge-base, 0.709) by +0.036; on TREC DL documents (FirstP) the best cross-encoder (gte-reranker-modernbert, 0.648) leads the best bi-encoder (e5-base, 0.643) by +0.004.

#### TREC DL on the full MS MARCO collections (nDCG@10)

Passages: every model reranks the official top-1000 of each judged query (43 and 54 queries), the protocol of sentence-transformers' TREC DL evaluation script (examples/training/ms_marco). That list is in no rank order, so it gives no BM25 row (Anserini's BM25 scores about 0.506 and 0.480 on the full collection). Documents: the official BM25 top-100 (43 and 45 queries); FirstP reads the start of each document, MaxP the best of its first four 200-word windows.

| System | DL19 passages | DL20 passages | Both (97 q) | DL19 docs FirstP | DL19 docs MaxP | DL20 docs FirstP | DL20 docs MaxP |
|---|---|---|---|---|---|---|---|
| BM25 | n/a | n/a | n/a | 0.517 | n/a | 0.498 | n/a |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.674 | 0.647 | 0.659 | 0.624 | 0.655 | 0.559 | 0.559 |
| bge-small (bi, 33M, broad) | 0.691 | 0.708 | 0.701 | 0.661 | 0.668 | 0.620 | 0.606 |
| bge-base (bi, 109M, broad) | 0.708 | 0.709 | 0.709 | 0.666 | 0.667 | 0.609 | 0.610 |
| e5-base (bi, 109M, broad) | 0.693 | 0.715 | 0.705 | 0.651 | 0.659 | **0.636** | **0.642** |
| qwen3-embedding-0.6b (bi, 596M, broad) | 0.664 | 0.679 | 0.673 | 0.643 | 0.659 | 0.602 | 0.584 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.698 | 0.652 | 0.672 | 0.612 | 0.647 | 0.598 | 0.604 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.736 | 0.744 | 0.740 | 0.650 | **0.694** | 0.600 | 0.623 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | **0.743** | **0.747** | **0.745** | 0.641 | 0.687 | 0.599 | 0.624 |
| bge-reranker-base (cross, 278M, broad) | 0.729 | 0.745 | 0.738 | 0.660 | 0.656 | 0.606 | 0.589 |
| gte-reranker-modernbert (cross, 149M, broad) | 0.727 | 0.721 | 0.724 | **0.671** | 0.680 | 0.625 | 0.629 |
| qwen3-reranker-0.6b (cross, 596M, broad) | 0.695 | 0.673 | 0.683 | 0.661 | 0.686 | 0.621 | 0.615 |
| ours-modernbert-bi (ours, bi, 149M) | 0.624 | 0.592 | 0.606 | 0.612 | 0.620 | 0.543 | 0.559 |
| ours-qwen3-bi (ours, bi, 596M) | 0.674 | 0.664 | 0.668 | 0.639 | 0.662 | 0.567 | 0.573 |
| ours-modernbert-ce (ours, cross, 149M) | 0.675 | 0.673 | 0.674 | 0.648 | 0.656 | 0.596 | 0.587 |
| ours-qwen3-ce (ours, cross, 596M) | 0.708 | 0.665 | 0.684 | 0.651 | 0.685 | 0.592 | 0.587 |

#### The course subset (MS MARCO dev, TREC DL)

In domain, the best cross-encoder (bge-reranker-base, dev MRR@10 0.635) beats the best bi-encoder (e5-base, 0.605) by +0.031, and every model beats BM25 (0.398) on the same 100 candidates.

##### MS MARCO and TREC DL (1M course subset)

| System | Dev MRR@10 | Dev MAP | DL19 nDCG@10 | DL19 nDCG@100 | DL19 MAP | DL20 nDCG@10 | DL20 nDCG@100 | DL20 MAP |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.398 | 0.400 | 0.452 | 0.534 | 0.248 | 0.491 | 0.510 | 0.272 |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.565 | 0.560 | 0.690 | 0.599 | 0.354 | 0.640 | 0.579 | 0.376 |
| bge-small (bi, 33M, broad) | 0.591 | 0.587 | 0.702 | 0.610 | 0.365 | 0.687 | 0.599 | 0.415 |
| bge-base (bi, 109M, broad) | 0.598 | 0.594 | 0.724 | 0.617 | 0.377 | 0.693 | 0.602 | 0.415 |
| e5-base (bi, 109M, broad) | 0.604 | 0.600 | 0.696 | 0.613 | 0.378 | 0.708 | 0.607 | 0.432 |
| qwen3-embedding-0.6b (bi, 596M, broad) | 0.561 | 0.558 | 0.680 | 0.599 | 0.364 | 0.668 | 0.587 | 0.397 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.590 | 0.585 | 0.695 | 0.611 | 0.374 | 0.655 | 0.588 | 0.387 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.633 | 0.627 | 0.736 | 0.624 | 0.402 | 0.729 | 0.614 | 0.435 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.634 | 0.628 | **0.746** | **0.629** | **0.411** | 0.729 | 0.614 | 0.438 |
| bge-reranker-base (cross, 278M, broad) | **0.636** | **0.629** | 0.734 | 0.619 | 0.401 | **0.750** | **0.616** | **0.447** |
| gte-reranker-modernbert (cross, 149M, broad) | 0.624 | 0.619 | 0.721 | 0.619 | 0.400 | 0.710 | 0.607 | 0.418 |
| qwen3-reranker-0.6b (cross, 596M, broad) | 0.604 | 0.599 | 0.701 | 0.616 | 0.390 | 0.686 | 0.600 | 0.420 |

### 5.3 RQ2: transfer to other collections

Across all 13 BEIR sets, the best bi-encoder is qwen3-embedding-0.6b (0.536) and the best cross-encoder qwen3-reranker-0.6b (0.552); BM25 on the same pools scores 0.406, and every model beats it.

On BEIR (5 collections, nDCG@10), the best bi-encoder is qwen3-embedding-0.6b (0.514) and the best cross-encoder qwen3-reranker-0.6b (0.525); BM25 scores 0.437. msmarco-minilm-bi falls below BM25 (0.406).

On BRIGHT (12 reasoning-intensive tasks, nDCG@10), the best model is qwen3-embedding-0.6b (0.170); BM25 scores 0.113.

On FreshStack (5 technical domains, α-nDCG@10), the best model is qwen3-embedding-0.6b (0.289); BM25 scores 0.216.

On NevIR (negation; pairwise accuracy), the best model is gte-reranker-modernbert (0.471).

![Figure 1. In-domain against out-of-domain quality. Blue circles: bi-encoders; orange triangles: cross-encoders; hollow: trained on MS MARCO only; grey: trained by us.](figures/fig-transfer.png)

*Figure 1. In-domain against out-of-domain quality. Blue circles: bi-encoders; orange triangles: cross-encoders; hollow: trained on MS MARCO only; grey: trained by us.*

#### BEIR (nDCG@10)

| System | SciFact | NFCorpus | TREC-COVID | Touché | DBPedia | Average |
|---|---|---|---|---|---|---|
| BM25 | 0.660 | 0.307 | 0.580 | **0.365** | 0.273 | 0.437 |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.553 | 0.302 | 0.637 | 0.241 | 0.299 | 0.406 |
| bge-small (bi, 33M, broad) | 0.708 | 0.339 | 0.760 | 0.292 | 0.377 | 0.495 |
| bge-base (bi, 109M, broad) | 0.727 | 0.347 | 0.768 | 0.284 | 0.376 | 0.501 |
| e5-base (bi, 109M, broad) | 0.704 | 0.346 | 0.741 | 0.296 | 0.387 | 0.495 |
| qwen3-embedding-0.6b (bi, 596M, broad) | 0.706 | 0.351 | 0.833 | 0.315 | 0.367 | 0.514 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.667 | 0.330 | 0.666 | 0.229 | 0.361 | 0.451 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.678 | 0.343 | 0.701 | 0.272 | **0.413** | 0.481 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.678 | 0.324 | 0.713 | 0.270 | 0.411 | 0.479 |
| bge-reranker-base (cross, 278M, broad) | 0.701 | 0.307 | 0.648 | 0.282 | 0.390 | 0.466 |
| gte-reranker-modernbert (cross, 149M, broad) | **0.747** | 0.337 | 0.772 | 0.301 | 0.392 | 0.510 |
| qwen3-reranker-0.6b (cross, 596M, broad) | 0.746 | **0.361** | **0.839** | 0.278 | 0.403 | **0.525** |
| ours-modernbert-bi (ours, bi, 149M) | 0.552 | 0.290 | 0.706 | 0.226 | 0.292 | 0.413 |
| ours-qwen3-bi (ours, bi, 596M) | 0.641 | 0.331 | 0.753 | 0.257 | 0.348 | 0.466 |
| ours-modernbert-ce (ours, cross, 149M) | 0.557 | 0.331 | 0.779 | 0.319 | 0.383 | 0.474 |
| ours-qwen3-ce (ours, cross, 596M) | 0.707 | 0.338 | 0.773 | 0.280 | 0.371 | 0.494 |

#### Eight more BEIR sets (nDCG@10, BM25 top-100, at most 500 seeded test queries each)

With the five sets of comparison 02, 13 of BEIR's 18 sets (the rest are licensed, unavailable, or CQADupStack's 12 forums). A document whose id equals the query's own is removed, as BEIR does.

| System | FiQA | ArguAna | SCIDOCS | Quora | NQ | HotpotQA | FEVER | C-FEVER | Average (8) | Average (13) |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.249 | 0.408 | 0.156 | 0.764 | 0.270 | 0.570 | 0.526 | 0.143 | 0.386 | 0.406 |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.263 | 0.411 | 0.146 | 0.838 | 0.397 | 0.521 | 0.634 | 0.200 | 0.426 | 0.419 |
| bge-small (bi, 33M, broad) | 0.386 | 0.614 | 0.201 | 0.883 | 0.442 | 0.691 | 0.818 | 0.292 | 0.541 | 0.523 |
| bge-base (bi, 109M, broad) | 0.392 | 0.635 | 0.212 | **0.888** | 0.493 | 0.704 | 0.817 | 0.286 | 0.553 | 0.533 |
| e5-base (bi, 109M, broad) | 0.389 | 0.500 | 0.187 | 0.865 | 0.513 | 0.678 | 0.803 | 0.281 | 0.527 | 0.514 |
| qwen3-embedding-0.6b (bi, 596M, broad) | **0.429** | 0.653 | **0.217** | 0.878 | 0.465 | 0.657 | 0.804 | 0.296 | 0.550 | 0.536 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.284 | 0.350 | 0.155 | 0.821 | 0.433 | 0.624 | 0.628 | 0.177 | 0.434 | 0.440 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.352 | 0.433 | 0.170 | 0.838 | 0.509 | 0.693 | 0.789 | 0.238 | 0.503 | 0.495 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.355 | 0.343 | 0.171 | 0.844 | 0.520 | 0.698 | 0.801 | 0.247 | 0.497 | 0.490 |
| bge-reranker-base (cross, 278M, broad) | 0.335 | 0.287 | 0.159 | 0.718 | **0.533** | **0.766** | 0.859 | **0.330** | 0.498 | 0.486 |
| gte-reranker-modernbert (cross, 149M, broad) | 0.417 | 0.619 | 0.197 | 0.879 | 0.514 | 0.730 | **0.865** | 0.229 | 0.556 | 0.538 |
| qwen3-reranker-0.6b (cross, 596M, broad) | 0.390 | **0.660** | 0.213 | 0.870 | 0.523 | 0.748 | 0.833 | 0.308 | **0.568** | **0.552** |
| ours-modernbert-bi (ours, bi, 149M) | 0.272 | 0.467 | 0.144 | 0.850 | 0.370 | 0.516 | 0.677 | 0.228 | 0.440 | 0.430 |
| ours-qwen3-bi (ours, bi, 596M) | 0.338 | 0.508 | 0.182 | 0.839 | 0.432 | 0.587 | 0.727 | 0.242 | 0.482 | 0.476 |
| ours-modernbert-ce (ours, cross, 149M) | 0.363 | 0.085 | 0.144 | 0.844 | 0.465 | 0.576 | 0.767 | 0.129 | 0.422 | 0.442 |
| ours-qwen3-ce (ours, cross, 596M) | 0.356 | 0.531 | 0.186 | 0.836 | 0.478 | 0.627 | 0.733 | 0.189 | 0.492 | 0.493 |

#### BRIGHT (nDCG@10, excluded ids removed)

| System | StackExchange | Coding | Theorem | Average (12) |
|---|---|---|---|---|
| BM25 | 0.106 | 0.198 | 0.071 | 0.113 |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.102 | 0.146 | 0.062 | 0.099 |
| bge-small (bi, 33M, broad) | 0.159 | 0.198 | 0.084 | 0.147 |
| bge-base (bi, 109M, broad) | 0.164 | **0.231** | 0.084 | 0.155 |
| e5-base (bi, 109M, broad) | 0.149 | 0.184 | 0.092 | 0.141 |
| qwen3-embedding-0.6b (bi, 596M, broad) | **0.181** | 0.202 | 0.124 | **0.170** |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.136 | 0.179 | 0.064 | 0.126 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.140 | 0.224 | 0.051 | 0.132 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.089 | 0.145 | 0.033 | 0.084 |
| bge-reranker-base (cross, 278M, broad) | 0.106 | 0.137 | 0.060 | 0.100 |
| gte-reranker-modernbert (cross, 149M, broad) | 0.134 | 0.194 | 0.095 | 0.134 |
| qwen3-reranker-0.6b (cross, 596M, broad) | 0.168 | 0.225 | **0.136** | 0.169 |

#### FreshStack (official nugget metrics, average of 5 domains)

| System | α-nDCG@10 | Coverage@20 | Recall@50 | α-nDCG@10 angular | α-nDCG@10 godot | α-nDCG@10 langchain | α-nDCG@10 laravel | α-nDCG@10 yolo |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.216 | 0.464 | 0.307 | 0.279 | 0.125 | 0.196 | 0.307 | 0.175 |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.163 | 0.404 | 0.276 | 0.197 | 0.104 | 0.190 | 0.215 | 0.110 |
| bge-small (bi, 33M, broad) | 0.235 | 0.498 | 0.312 | 0.256 | 0.175 | 0.229 | 0.304 | 0.210 |
| bge-base (bi, 109M, broad) | 0.241 | 0.530 | 0.322 | 0.298 | 0.177 | 0.228 | 0.316 | 0.183 |
| e5-base (bi, 109M, broad) | 0.231 | 0.531 | 0.320 | 0.279 | 0.153 | 0.214 | 0.313 | 0.193 |
| qwen3-embedding-0.6b (bi, 596M, broad) | **0.289** | **0.564** | **0.341** | **0.340** | **0.203** | 0.263 | **0.366** | **0.272** |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.169 | 0.419 | 0.270 | 0.215 | 0.136 | 0.185 | 0.191 | 0.117 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.168 | 0.423 | 0.277 | 0.218 | 0.141 | 0.185 | 0.197 | 0.098 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.126 | 0.377 | 0.252 | 0.163 | 0.117 | 0.118 | 0.138 | 0.095 |
| bge-reranker-base (cross, 278M, broad) | 0.139 | 0.396 | 0.274 | 0.172 | 0.097 | 0.130 | 0.183 | 0.114 |
| gte-reranker-modernbert (cross, 149M, broad) | 0.192 | 0.459 | 0.304 | 0.215 | 0.138 | 0.214 | 0.220 | 0.175 |
| qwen3-reranker-0.6b (cross, 596M, broad) | 0.244 | 0.537 | 0.327 | 0.269 | 0.166 | **0.272** | 0.298 | 0.213 |

#### NevIR negation (pairwise accuracy; random = 0.25)

| System | Pairwise accuracy |
|---|---|
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.069 |
| bge-small (bi, 33M, broad) | 0.156 |
| bge-base (bi, 109M, broad) | 0.174 |
| e5-base (bi, 109M, broad) | 0.189 |
| qwen3-embedding-0.6b (bi, 596M, broad) | 0.135 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.132 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.156 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.004 |
| bge-reranker-base (cross, 278M, broad) | 0.322 |
| gte-reranker-modernbert (cross, 149M, broad) | **0.471** |
| qwen3-reranker-0.6b (cross, 596M, broad) | 0.363 |

### 5.4 RQ3: which methods are more robust

Cross-encoders win in domain (best vs best: +0.031 dev MRR@10), but the lead does not hold everywhere. Out of domain (best cross-encoder minus best bi-encoder): BEIR +0.011, BRIGHT -0.001, FreshStack -0.045, long documents +0.003, NevIR negation +0.282. A bi-encoder is best on BRIGHT, FreshStack (qwen3-embedding-0.6b); cross-encoders keep the lead on BEIR, long documents, NevIR negation. For both architectures, models trained only on MS MARCO transfer worst (transfer ratio: MS MARCO only bi -0.16; MS MARCO only cross 0.13; broad bi 0.29; broad cross 0.27; §4.3).

Transfer ratio (BEIR gain over BM25 ÷ in-domain gain over BM25), by group: MS MARCO only bi-encoders -0.16; MS MARCO only cross-encoders 0.13; broad bi-encoders 0.29; broad cross-encoders 0.27. A ratio near 1 means the in-domain gain carries over to new collections.

How well the in-domain ranking of models predicts their ranking elsewhere (Kendall τ against TREC DL 2019+2020): BEIR-13 τ = +0.28; BRIGHT τ = -0.12; FreshStack τ = -0.24; NevIR τ = +0.33; TREC DL documents τ = +0.39.

One typo per query costs bi-encoders -9.1% nDCG@10 on average (7 models) and cross-encoders -8.8% (8 models), on identical candidates.

![Figure 2. Best cross-encoder minus best bi-encoder per collection, with 95% paired bootstrap intervals. An interval crossing 0 is not a significant difference.](figures/fig-gaps.png)

*Figure 2. Best cross-encoder minus best bi-encoder per collection, with 95% paired bootstrap intervals. An interval crossing 0 is not a significant difference.*

#### Robustness: in-domain vs out-of-domain

Gain over BM25 on the same pools. In-domain = mean nDCG@10 over DL19 and DL20; out-of-domain = BEIR average nDCG@10. A transfer ratio near 1 means the in-domain gain carries over.

| System | In-domain nDCG@10 | BEIR nDCG@10 | Gain in-domain | Gain on BEIR | Transfer ratio |
|---|---|---|---|---|---|
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.665 | 0.406 | 0.193 | -0.031 | -0.16 |
| bge-small (bi, 33M, broad) | 0.695 | 0.495 | 0.223 | 0.058 | 0.26 |
| bge-base (bi, 109M, broad) | 0.708 | 0.501 | 0.237 | 0.063 | 0.27 |
| e5-base (bi, 109M, broad) | 0.702 | 0.495 | 0.230 | 0.058 | 0.25 |
| qwen3-embedding-0.6b (bi, 596M, broad) | 0.674 | 0.514 | 0.203 | 0.077 | 0.38 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.675 | 0.451 | 0.204 | 0.014 | 0.07 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.733 | 0.481 | 0.261 | 0.044 | 0.17 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.737 | 0.479 | 0.266 | 0.042 | 0.16 |
| bge-reranker-base (cross, 278M, broad) | 0.742 | 0.466 | 0.271 | 0.029 | 0.11 |
| gte-reranker-modernbert (cross, 149M, broad) | 0.716 | 0.510 | 0.244 | 0.073 | 0.30 |
| qwen3-reranker-0.6b (cross, 596M, broad) | 0.693 | 0.525 | 0.222 | 0.088 | 0.40 |

##### By training data and architecture

| Group | Models | Mean transfer ratio |
|---|---|---|
| MS MARCO-only training, bi-encoders | 1 | -0.16 |
| MS MARCO-only training, cross-encoders | 3 | 0.13 |
| Broad training, bi-encoders | 4 | 0.29 |
| Broad training, cross-encoders | 3 | 0.27 |

#### Does the in-domain ranking of models carry over? (Kendall τ)

τ between the models' order on TREC DL 2019+2020 (course subset) and their order on each other collection. Near 1: the in-domain winner wins there too; near 0: in-domain results say little.

| Collection | Models | Kendall τ | p |
|---|---|---|---|
| TREC DL full collection (passages) | 15 | +0.87 | 0.000 |
| TREC DL documents (FirstP) | 15 | +0.39 | 0.046 |
| BEIR (13 sets) | 15 | +0.28 | 0.169 |
| BRIGHT (12 tasks) | 15 | -0.12 | 0.559 |
| FreshStack (5 domains) | 15 | -0.24 | 0.239 |
| NevIR | 15 | +0.33 | 0.092 |
| Queries with a typo | 15 | +0.54 | 0.004 |

#### Best cross-encoder vs best bi-encoder (paired bootstrap, 95% interval)

| Collection | Metric | Cross vs bi | Mean difference | 95% interval |
|---|---|---|---|---|
| trec-dl19-full | ndcg@10 | minilm-l12-ce vs bge-base | +0.035 | [0.010, 0.059] |
| trec-dl20-full | ndcg@10 | minilm-l12-ce vs e5-base | +0.031 | [-0.002, 0.067] |
| trec-dl19-doc | ndcg@10 | gte-reranker-modernbert vs bge-base | +0.005 | [-0.029, 0.041] |
| trec-dl20-doc | ndcg@10 | gte-reranker-modernbert vs e5-base | -0.010 | [-0.041, 0.021] |
| scifact | ndcg@10 | gte-reranker-modernbert vs bge-base | +0.020 | [-0.008, 0.047] |
| nfcorpus | ndcg@10 | qwen3-reranker-0.6b vs qwen3-embedding-0.6b | +0.010 | [0.000, 0.021] |
| trec-covid | ndcg@10 | qwen3-reranker-0.6b vs qwen3-embedding-0.6b | +0.006 | [-0.019, 0.032] |
| webis-touche2020 | ndcg@10 | ours-modernbert-ce vs qwen3-embedding-0.6b | +0.004 | [-0.045, 0.054] |
| dbpedia-entity | ndcg@10 | minilm-l6-ce vs e5-base | +0.026 | [0.015, 0.038] |
| fiqa | ndcg@10 | gte-reranker-modernbert vs qwen3-embedding-0.6b | -0.012 | [-0.026, 0.003] |
| arguana | ndcg@10 | qwen3-reranker-0.6b vs qwen3-embedding-0.6b | +0.007 | [-0.014, 0.027] |
| scidocs | ndcg@10 | qwen3-reranker-0.6b vs qwen3-embedding-0.6b | -0.004 | [-0.013, 0.005] |
| quora | ndcg@10 | gte-reranker-modernbert vs bge-base | -0.009 | [-0.022, 0.004] |
| nq | ndcg@10 | bge-reranker-base vs e5-base | +0.020 | [-0.004, 0.044] |
| hotpotqa | ndcg@10 | bge-reranker-base vs bge-base | +0.061 | [0.047, 0.075] |
| fever | ndcg@10 | gte-reranker-modernbert vs bge-small | +0.047 | [0.033, 0.062] |
| climate-fever | ndcg@10 | bge-reranker-base vs qwen3-embedding-0.6b | +0.034 | [0.018, 0.048] |

![Figure 3. Relative change in nDCG@10 when every query has one typo (same candidates).](figures/fig-typos.png)

*Figure 3. Relative change in nDCG@10 when every query has one typo (same candidates).*

#### One typo per query (TREC DL 2019+2020, 97 queries, same candidates)

Each query gets one deterministic typo (swap, drop, repeat or neighbouring key, in one word of four or more letters; Zhuang & Zuccon 2021). The candidates stay the clean query's BM25 top-100, so the change is the reranker's own sensitivity. The nine BERT-size released models were scored with typos on CPU in fp32, everything else on a T4 in fp16; rescoring minilm-l12-ce's clean DL 2019 run in fp32 changes nDCG@10 by 0.0008 per query on average (0.7465 vs 0.7458), far below the typo effects.

| System | Clean nDCG@10 | With typo | Change | 95% interval | Relative |
|---|---|---|---|---|---|
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.662 | 0.584 | -0.078 | [-0.117, -0.042] | -11.8% |
| bge-small (bi, 33M, broad) | 0.694 | 0.613 | -0.081 | [-0.111, -0.052] | -11.7% |
| bge-base (bi, 109M, broad) | 0.707 | 0.631 | -0.075 | [-0.102, -0.049] | -10.6% |
| e5-base (bi, 109M, broad) | 0.703 | 0.646 | -0.057 | [-0.080, -0.034] | -8.1% |
| qwen3-embedding-0.6b (bi, 596M, broad) | 0.674 | 0.626 | -0.048 | [-0.070, -0.028] | -7.1% |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.673 | 0.568 | -0.105 | [-0.146, -0.067] | -15.6% |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.732 | 0.643 | -0.089 | [-0.123, -0.056] | -12.2% |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.736 | 0.648 | -0.088 | [-0.126, -0.053] | -11.9% |
| bge-reranker-base (cross, 278M, broad) | 0.743 | 0.695 | -0.048 | [-0.069, -0.029] | -6.5% |
| gte-reranker-modernbert (cross, 149M, broad) | 0.715 | 0.666 | -0.049 | [-0.074, -0.026] | -6.8% |
| qwen3-reranker-0.6b (cross, 596M, broad) | 0.692 | 0.644 | -0.048 | [-0.074, -0.026] | -6.9% |
| ours-modernbert-bi (ours, bi, 149M) | 0.631 | 0.575 | -0.057 | [-0.080, -0.036] | -9.0% |
| ours-qwen3-bi (ours, bi, 596M) | 0.681 | 0.642 | -0.039 | [-0.055, -0.023] | -5.7% |
| ours-modernbert-ce (ours, cross, 149M) | 0.678 | 0.651 | -0.027 | [-0.048, -0.007] | -4.0% |
| ours-qwen3-ce (ours, cross, 596M) | 0.700 | 0.655 | -0.045 | [-0.070, -0.023] | -6.5% |
| ft-bge-base (bi, 109M, fine-tuned by us) | 0.709 | 0.648 | -0.061 | [-0.086, -0.038] | -8.6% |
| ft-e5-base (bi, 109M, fine-tuned by us) | 0.697 | 0.639 | -0.059 | [-0.086, -0.031] | -8.4% |
| ft-minilm-l12-ce (cross, 33M, fine-tuned by us) | 0.737 | 0.642 | -0.095 | [-0.131, -0.060] | -12.8% |
| ft-gte-reranker-modernbert (cross, 149M, fine-tuned by us) | 0.721 | 0.673 | -0.048 | [-0.074, -0.023] | -6.6% |
| ft-bge-reranker-base (cross, 278M, fine-tuned by us) | 0.727 | 0.686 | -0.041 | [-0.061, -0.021] | -5.7% |

##### Mean relative change by architecture (released and our own models)

| Architecture | Models | Mean relative change |
|---|---|---|
| bi | 7 | -9.1% |
| cross | 8 | -8.8% |

### 5.5 Bi-encoders as first-stage retrievers

As first-stage retrievers over the whole corpus, the best bi-encoder raises Recall@100 over BM25 on msmarco-dev by +0.163, trec-dl19 by +0.174, trec-dl20 by +0.171, scifact by +0.077, nfcorpus by +0.100, trec-covid by +0.044, webis-touche2020 by -0.093, dbpedia-entity by +0.136.

#### Recall@100: BM25 vs dense retrieval over the whole corpus

| Collection | BM25 | Dense bi-encoders |
|---|---|---|
| msmarco-dev | 0.803 | bge-base 0.964 (nDCG@10 0.691) | bge-small 0.957 (nDCG@10 0.680) | e5-base 0.966 (nDCG@10 0.698) | ft-bge-base 0.966 (nDCG@10 0.682) | ft-e5-base 0.954 (nDCG@10 0.672) | msmarco-minilm-bi 0.937 (nDCG@10 0.635) | ours-modernbert-bi 0.860 (nDCG@10 0.523) |
| trec-dl19 | 0.554 | bge-base 0.719 (nDCG@10 0.744) | bge-small 0.701 (nDCG@10 0.722) | e5-base 0.728 (nDCG@10 0.728) | ft-bge-base 0.700 (nDCG@10 0.747) | ft-e5-base 0.709 (nDCG@10 0.720) | msmarco-minilm-bi 0.635 (nDCG@10 0.697) | ours-modernbert-bi 0.585 (nDCG@10 0.615) |
| trec-dl20 | 0.617 | bge-base 0.782 (nDCG@10 0.714) | bge-small 0.764 (nDCG@10 0.708) | e5-base 0.789 (nDCG@10 0.723) | ft-bge-base 0.780 (nDCG@10 0.706) | ft-e5-base 0.775 (nDCG@10 0.704) | msmarco-minilm-bi 0.732 (nDCG@10 0.663) | ours-modernbert-bi 0.631 (nDCG@10 0.571) |
| scifact | 0.886 | bge-base 0.963 (nDCG@10 0.739) | bge-small 0.942 (nDCG@10 0.712) | e5-base 0.963 (nDCG@10 0.721) | ft-bge-base 0.959 (nDCG@10 0.734) | ft-e5-base 0.949 (nDCG@10 0.697) | msmarco-minilm-bi 0.836 (nDCG@10 0.495) | ours-modernbert-bi 0.826 (nDCG@10 0.486) |
| nfcorpus | 0.237 | bge-base 0.337 (nDCG@10 0.373) | bge-small 0.311 (nDCG@10 0.343) | e5-base 0.319 (nDCG@10 0.355) | ft-bge-base 0.332 (nDCG@10 0.364) | ft-e5-base 0.318 (nDCG@10 0.341) | msmarco-minilm-bi 0.233 (nDCG@10 0.255) | ours-modernbert-bi 0.217 (nDCG@10 0.212) |
| trec-covid | 0.097 | bge-base 0.141 (nDCG@10 0.779) | bge-small 0.133 (nDCG@10 0.757) | e5-base 0.128 (nDCG@10 0.695) | ft-bge-base 0.141 (nDCG@10 0.790) | ft-e5-base 0.115 (nDCG@10 0.630) | msmarco-minilm-bi 0.069 (nDCG@10 0.479) | ours-modernbert-bi 0.097 (nDCG@10 0.566) |
| webis-touche2020 | 0.579 | bge-base 0.486 (nDCG@10 0.259) | bge-small 0.484 (nDCG@10 0.259) | e5-base 0.474 (nDCG@10 0.264) | ft-bge-base 0.480 (nDCG@10 0.219) | ft-e5-base 0.415 (nDCG@10 0.183) | msmarco-minilm-bi 0.406 (nDCG@10 0.178) | ours-modernbert-bi 0.393 (nDCG@10 0.169) |
| dbpedia-entity | 0.407 | bge-base 0.530 (nDCG@10 0.408) | bge-small 0.502 (nDCG@10 0.400) | e5-base 0.543 (nDCG@10 0.422) | ft-bge-base 0.514 (nDCG@10 0.408) | ft-e5-base 0.519 (nDCG@10 0.414) | msmarco-minilm-bi 0.325 (nDCG@10 0.292) | ours-modernbert-bi 0.243 (nDCG@10 0.212) |

### 5.6 RQ4: our own encoders, architecture alone

With the same ModernBERT-base backbone, data and hard negatives, the cross-encoder reaches dev MRR@10 0.599 vs the bi-encoder's 0.510: architecture alone is worth +0.089.

The same comparison on a decoder LLM: Qwen3-0.6B trained by us as a bi-encoder reaches dev MRR@10 0.563 and as a cross-encoder 0.581 (+0.018), against +0.089 for ModernBERT.

Over three training seeds, dev MRR@10 is 0.515 ± 0.005 for our bi-encoder and 0.593 ± 0.011 for our cross-encoder: the cross − bi gap (+0.078 ± 0.015) is far larger than the seed-to-seed spread.

#### Same backbone (ModernBERT-base), same data: bi-encoder vs cross-encoder

Both are ModernBERT-base trained by us on the same 15,761 MS MARCO training queries with the same BM25 hard negatives. Only the architecture differs.

| Measure | Bi-encoder (ours) | Cross-encoder (ours) | Cross − bi |
|---|---|---|---|
| MS MARCO dev MRR@10 | 0.510 | 0.599 | +0.089 |
| TREC DL19 nDCG@10 | 0.658 | 0.683 | +0.025 |
| TREC DL20 nDCG@10 | 0.610 | 0.674 | +0.064 |
| BEIR average nDCG@10 | 0.413 | 0.474 | +0.061 |
| BRIGHT average nDCG@10 | 0.107 | 0.098 | -0.008 |
| FreshStack average α-nDCG@10 | 0.182 | 0.107 | -0.074 |
| BRIGHT documents, FirstP nDCG@10 | 0.218 | 0.172 | -0.046 |
| NevIR pairwise accuracy | 0.104 | 0.272 | +0.168 |

#### Same backbone (Qwen3-0.6B), same data: bi-encoder vs cross-encoder

Both are Qwen3-0.6B trained by us on the same 15,761 MS MARCO training queries with the same BM25 hard negatives. Only the architecture differs.

| Measure | Bi-encoder (ours) | Cross-encoder (ours) | Cross − bi |
|---|---|---|---|
| MS MARCO dev MRR@10 | 0.563 | 0.581 | +0.018 |
| TREC DL19 nDCG@10 | 0.696 | 0.714 | +0.019 |
| TREC DL20 nDCG@10 | 0.669 | 0.689 | +0.019 |
| BEIR average nDCG@10 | 0.466 | 0.494 | +0.028 |
| BRIGHT average nDCG@10 | 0.150 | 0.121 | -0.028 |
| FreshStack average α-nDCG@10 | 0.251 | 0.223 | -0.027 |
| BRIGHT documents, FirstP nDCG@10 | 0.286 | 0.276 | -0.010 |
| NevIR pairwise accuracy | 0.155 | 0.338 | +0.182 |

#### Our encoders against the best published model

| Measure | Best published | ours-modernbert-bi | ours-modernbert-ce | ours-qwen3-bi | ours-qwen3-ce |
|---|---|---|---|---|---|
| MS MARCO dev MRR@10 | 0.636 (bge-reranker-base) | 0.510 | 0.599 | 0.563 | 0.581 |
| TREC DL19 nDCG@10 | 0.746 (minilm-l12-ce) | 0.658 | 0.683 | 0.696 | 0.714 |
| TREC DL20 nDCG@10 | 0.750 (bge-reranker-base) | 0.610 | 0.674 | 0.669 | 0.689 |
| BEIR average nDCG@10 | 0.525 (qwen3-reranker-0.6b) | 0.413 | 0.474 | 0.466 | 0.494 |
| BRIGHT average nDCG@10 | 0.170 (qwen3-embedding-0.6b) | 0.107 | 0.098 | 0.150 | 0.121 |
| FreshStack average α-nDCG@10 | 0.289 (qwen3-embedding-0.6b) | 0.182 | 0.107 | 0.251 | 0.223 |

#### Training seeds 13 (the main models), 14 and 15

The ModernBERT pair retrained twice more with only the seed changed (initialisation, data order, negative sampling).

| Model | Dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 | BEIR (5) nDCG@10 | DL19+20 with typo |
|---|---|---|---|---|---|
| ours-modernbert-bi | 0.510 | 0.658 | 0.610 | 0.413 | 0.575 |
| ours-modernbert-bi-s14 | 0.519 | 0.670 | 0.617 | 0.419 | 0.583 |
| ours-modernbert-bi-s15 | 0.516 | 0.667 | 0.612 | 0.413 | 0.588 |
| ours-modernbert-bi: mean ± sd | 0.515 ± 0.005 | 0.665 ± 0.006 | 0.613 ± 0.003 | 0.415 ± 0.004 | 0.582 ± 0.007 |
| ours-modernbert-ce | 0.599 | 0.683 | 0.674 | 0.474 | 0.651 |
| ours-modernbert-ce-s14 | 0.581 | 0.701 | 0.678 | 0.488 | 0.642 |
| ours-modernbert-ce-s15 | 0.600 | 0.703 | 0.676 | 0.491 | 0.634 |
| ours-modernbert-ce: mean ± sd | 0.593 ± 0.011 | 0.696 ± 0.011 | 0.676 ± 0.002 | 0.484 ± 0.009 | 0.642 ± 0.009 |

##### Cross − bi, paired by seed

| Measure | Seed 13 | Seed 14 | Seed 15 | Mean ± sd |
|---|---|---|---|---|
| Dev MRR@10 | 0.089 | 0.062 | 0.084 | +0.078 ± 0.015 |
| DL19 nDCG@10 | 0.025 | 0.031 | 0.035 | +0.031 ± 0.005 |
| DL20 nDCG@10 | 0.064 | 0.061 | 0.064 | +0.063 ± 0.002 |
| BEIR (5) nDCG@10 | 0.061 | 0.069 | 0.079 | +0.069 ± 0.009 |
| DL19+20 with typo | 0.076 | 0.059 | 0.046 | +0.060 ± 0.015 |

### 5.7 Documents: FirstP vs MaxP (BRIGHT long documents)

On BRIGHT long documents (FirstP, nDCG@10), the best model is qwen3-reranker-0.6b (0.315); BM25 scores 0.277.

#### BRIGHT long documents (8 tasks, nDCG@10)

FirstP truncates each document to the model's input limit. MaxP scores the first four 200-word windows and keeps the best; it is run for one or two models of each kind (n/a for the rest), since each document costs four model passes.

| System | FirstP | MaxP |
|---|---|---|
| BM25 | 0.277 | n/a |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.219 | — |
| bge-small (bi, 33M, broad) | 0.297 | — |
| bge-base (bi, 109M, broad) | 0.304 | **0.339** |
| e5-base (bi, 109M, broad) | 0.290 | — |
| qwen3-embedding-0.6b (bi, 596M, broad) | 0.311 | — |
| ours-modernbert-bi (ours, bi, 149M) | 0.218 | — |
| ours-qwen3-bi (ours, bi, 596M) | 0.286 | — |
| ft-bge-base (bi, 109M, fine-tuned by us) | 0.301 | **0.339** |
| ft-e5-base (bi, 109M, fine-tuned by us) | 0.296 | n/a |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.241 | — |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.297 | — |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.210 | 0.215 |
| bge-reranker-base (cross, 278M, broad) | 0.181 | 0.205 |
| gte-reranker-modernbert (cross, 149M, broad) | 0.278 | — |
| qwen3-reranker-0.6b (cross, 596M, broad) | **0.314** | — |
| ours-modernbert-ce (ours, cross, 149M) | 0.172 | 0.195 |
| ours-qwen3-ce (ours, cross, 596M) | 0.276 | — |
| ft-minilm-l12-ce (cross, 33M, fine-tuned by us) | 0.191 | 0.190 |
| ft-gte-reranker-modernbert (cross, 149M, fine-tuned by us) | 0.260 | n/a |
| ft-bge-reranker-base (cross, 278M, fine-tuned by us) | 0.182 | 0.206 |

### 5.8 RQ5: published models fine-tuned on our data

Fine-tuning published models on our split changes dev MRR@10 by -0.004 (ft-bge-base), -0.013 (ft-e5-base), -0.006 (ft-minilm-l12-ce), -0.012 (ft-gte-reranker-modernbert), -0.003 (ft-bge-reranker-base).

Why fine-tuning did not help: on the 200 validation queries, the best checkpoint beat the released model by +0.012 (ft-bge-base), -0.003 (ft-e5-base), -0.000 (ft-minilm-l12-ce), +0.021 (ft-gte-reranker-modernbert), +0.004 (ft-bge-reranker-base). These gains are within validation noise (200 queries), and choosing the best of eight noisy checkpoints overstates them, so the test numbers fall back. For ft-e5-base and ft-minilm-l12-ce, no checkpoint beat the released weights, but a trained checkpoint was still kept because the released weights were not a candidate. More fundamentally, our 15,761 queries with BM25 negatives are weaker supervision than the original training: the MiniLM cross-encoders were distilled from a teacher ensemble on all 500k MS MARCO queries, and BGE and E5 were trained contrastively with large batches and mined hard negatives. Continuing on weaker labels moves them away from that optimum.

#### As released vs fine-tuned on our training split

Each published model is trained further on exactly the data our models use (the 15,761 MS MARCO training queries of the 1M subset, the same BM25 hard negatives, 2,000 steps, checkpoint chosen on the same validation queries), keeping its own head, pooling, prefixes and input limit. Gains in-domain with losses out of domain mean the extra training narrowed the model.

| Model | Dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 | BEIR nDCG@10 | BRIGHT nDCG@10 | FreshStack α-nDCG@10 | BRIGHT docs FirstP | NevIR |
|---|---|---|---|---|---|---|---|---|
| bge-base as released | 0.598 | 0.724 | 0.693 | 0.501 | 0.155 | 0.241 | 0.304 | 0.174 |
| ft-bge-base (fine-tuned) | 0.594 | 0.726 | 0.695 | 0.495 | 0.154 | 0.233 | 0.301 | 0.152 |
|   change | -0.004 | +0.002 | +0.002 | -0.005 | -0.001 | -0.007 | -0.003 | -0.022 |
| e5-base as released | 0.604 | 0.696 | 0.708 | 0.495 | 0.141 | 0.231 | 0.290 | 0.189 |
| ft-e5-base (fine-tuned) | 0.591 | 0.702 | 0.694 | 0.476 | 0.144 | 0.220 | 0.296 | 0.156 |
|   change | -0.013 | +0.006 | -0.014 | -0.019 | +0.004 | -0.011 | +0.006 | -0.033 |
| minilm-l12-ce as released | 0.634 | 0.746 | 0.729 | 0.479 | 0.084 | 0.126 | 0.210 | 0.004 |
| ft-minilm-l12-ce (fine-tuned) | 0.629 | 0.744 | 0.731 | 0.479 | 0.082 | 0.122 | 0.191 | 0.075 |
|   change | -0.006 | -0.002 | +0.003 | -0.000 | -0.002 | -0.004 | -0.019 | +0.072 |
| gte-reranker-modernbert as released | 0.624 | 0.721 | 0.710 | 0.510 | 0.134 | 0.192 | 0.278 | 0.471 |
| ft-gte-reranker-modernbert (fine-tuned) | 0.613 | 0.738 | 0.707 | 0.510 | 0.151 | 0.208 | 0.260 | 0.379 |
|   change | -0.012 | +0.017 | -0.003 | +0.001 | +0.017 | +0.015 | -0.018 | -0.092 |
| bge-reranker-base as released | 0.636 | 0.734 | 0.750 | 0.466 | 0.100 | 0.139 | 0.181 | 0.322 |
| ft-bge-reranker-base (fine-tuned) | 0.633 | 0.724 | 0.729 | 0.475 | 0.106 | 0.139 | 0.182 | 0.273 |
|   change | -0.003 | -0.010 | -0.021 | +0.010 | +0.007 | -0.001 | +0.002 | -0.049 |

### 5.9 RQ5: cost

Reranking 100 candidates takes from 36 ms (tinybert-ce) to 2444 ms (qwen3-reranker-0.6b) per query.

#### Reranking 100 BM25 candidates, one query at a time (TREC DL 2019)

Models we fine-tuned (comparison 07) keep the released architecture and input limit, so they cost the same as the released row. Cross-encoders read each query with each passage, so passage vectors cannot be stored (n/a).

| System | Device | ms / query | p95 ms | ms with stored passage vectors | GPU memory (MB) |
|---|---|---|---|---|---|
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | cuda | 62.8 | 80.3 | 4.7 | 236 |
| bge-small (bi, 33M, broad) | cuda | 93.8 | 118.4 | 7.9 | 257 |
| bge-base (bi, 109M, broad) | cuda | 205.5 | 250.3 | 8.1 | 585 |
| e5-base (bi, 109M, broad) | cuda | 215.0 | 257.9 | 8.3 | 588 |
| qwen3-embedding-0.6b (bi, 596M, broad) | cuda | 1566.9 | 1914.7 | 45.0 | 5187 |
| ours-modernbert-bi (ours, bi, 149M) | cuda | 494.5 | 599.6 | 17.9 | 799 |
| ours-qwen3-bi (ours, bi, 596M) | cuda | 1510.7 | 1844.0 | 45.9 | 4602 |
| tinybert-ce (cross, 4M, MS MARCO only) | cuda | 35.7 | 41.1 | n/a | 86 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | cuda | 63.0 | 82.0 | n/a | 247 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | cuda | 96.1 | 122.3 | n/a | 268 |
| bge-reranker-base (cross, 278M, broad) | cuda | 231.7 | 274.7 | n/a | 971 |
| gte-reranker-modernbert (cross, 149M, broad) | cuda | 479.6 | 585.9 | n/a | 827 |
| qwen3-reranker-0.6b (cross, 596M, broad) | cuda | 2444.0 | 2891.1 | n/a | 6280 |
| ours-modernbert-ce (ours, cross, 149M) | cuda | 541.7 | 665.6 | n/a | 826 |
| ours-qwen3-ce (ours, cross, 596M) | cuda | 2185.5 | 2808.9 | n/a | 5526 |

### 5.10 A third architecture: late interaction (ColBERTv2)

Late interaction (ColBERTv2, comparison 11) lies between the best bi-encoder and the best cross-encoder on 3 of 9 collection groups, below both on TREC DL documents, FirstP, BEIR, 13 sets (mean), BRIGHT, 12 tasks (mean), FreshStack (mean, alpha-nDCG@10), BRIGHT long documents, FirstP (mean), TREC DL 2019+2020 with one typo. On TREC DL 2019+2020 it scores 0.731 against 0.707 (best bi) and 0.743 (best cross); on the 13 BEIR sets 0.481 against 0.536 and 0.552. With stored token vectors it reranks 100 candidates in 16 ms per query (T4).

#### Late interaction (ColBERTv2) against the best bi-encoder and cross-encoder

ColBERTv2 encodes query and passage separately, like a bi-encoder, but keeps one 128-d vector per token and scores by MaxSim: each query token's best match in the passage, summed. Passage token vectors can be stored, so it sits between the two architectures in cost. It reranks the same candidates as every other model. Best = best published model of that architecture on that row.

| Collection | ColBERTv2 | Best bi-encoder | Best cross-encoder |
|---|---|---|---|
| MS MARCO dev, MRR@10 | 0.628 | 0.604 (e5-base) | 0.636 (bge-reranker-base) |
| TREC DL 2019+2020, 100 candidates | 0.731 | 0.707 (bge-base) | 0.743 (bge-reranker-base) |
| TREC DL 2019+2020, full collection (top 1,000) | 0.740 | 0.709 (bge-base) | 0.745 (minilm-l12-ce) |
| TREC DL documents, FirstP | 0.616 | 0.643 (e5-base) | 0.648 (gte-reranker-modernbert) |
| BEIR, 13 sets (mean) | 0.481 | 0.536 (qwen3-embedding-0.6b) | 0.552 (qwen3-reranker-0.6b) |
| BRIGHT, 12 tasks (mean) | 0.124 | 0.170 (qwen3-embedding-0.6b) | 0.169 (qwen3-reranker-0.6b) |
| FreshStack (mean, alpha-nDCG@10) | 0.159 | 0.289 (qwen3-embedding-0.6b) | 0.244 (qwen3-reranker-0.6b) |
| BRIGHT long documents, FirstP (mean) | 0.240 | 0.311 (qwen3-embedding-0.6b) | 0.314 (qwen3-reranker-0.6b) |
| TREC DL 2019+2020 with one typo | 0.644 | 0.646 (e5-base) | 0.695 (bge-reranker-base) |

##### NevIR (negation, pairwise accuracy)

| System | Accuracy | Best bi-encoder | Best cross-encoder |
|---|---|---|---|
| colbertv2 | 0.164 | 0.189 | 0.471 |

##### Paired difference on TREC DL 2019+2020 (nDCG@10, 95% bootstrap interval)

| Comparison | Difference | 95% interval | Queries |
|---|---|---|---|
| colbertv2 − bge-base (best bi-encoder) | +0.024 | [+0.007, +0.042] | 97 |
| colbertv2 − bge-reranker-base (best cross-encoder) | -0.012 | [-0.028, +0.005] | 97 |

#### Reranking 100 BM25 candidates, one query at a time (TREC DL 2019)

Models we fine-tuned (comparison 07) keep the released architecture and input limit, so they cost the same as the released row. Cross-encoders read each query with each passage, so passage vectors cannot be stored (n/a).

| System | Device | ms / query | p95 ms | ms with stored passage vectors | GPU memory (MB) |
|---|---|---|---|---|---|
| colbertv2 (late interaction, 110M, MS MARCO only) | cuda | 228.5 | 245.0 | 16.0 | 520 |

## 6. Limitations

- **ClueWeb09** is distributed only under a paid licence; BEIR, BRIGHT and FreshStack cover other domains instead.
- **Query caps.** The eight added BEIR sets use at most 500 seeded test queries each (the same for every model) to keep GPU time within budget; CQADupStack and the four licensed or unavailable BEIR sets are not included.
- **BM25.** Our BM25 is the course implementation (no stemming or stopwords, title and body as one field). It matches BEIR's published BM25 on FiQA, ArguAna, SCIDOCS and Quora but is lower on FEVER, NQ, HotpotQA and Climate-FEVER, so absolute BEIR numbers there are not leaderboard-comparable; every model reranks the same pools, so comparisons between models are unaffected. Every reranker is capped by its pool's recall (§5.5).
- **No dense retrieval for 0.6B models over whole corpora** (up to 5.4M documents): too costly on T4s; the Qwen models are evaluated as rerankers only.
- **MS MARCO dev** judges about one passage per query; TREC DL's dense judgments are the more reliable in-domain measure.
- **Precision.** Inference runs in fp16 on T4s; Qwen batches with non-finite scores are re-run in fp32.
- **Latency** is measured on a Kaggle T4, one query at a time.

## 7. Conclusion

- Cross-encoders win in domain (best vs best: +0.031 dev MRR@10), but the lead does not hold everywhere. Out of domain (best cross-encoder minus best bi-encoder): BEIR +0.011, BRIGHT -0.001, FreshStack -0.045, long documents +0.003, NevIR negation +0.282. A bi-encoder is best on BRIGHT, FreshStack (qwen3-embedding-0.6b); cross-encoders keep the lead on BEIR, long documents, NevIR negation. For both architectures, models trained only on MS MARCO transfer worst (transfer ratio: MS MARCO only bi -0.16; MS MARCO only cross 0.13; broad bi 0.29; broad cross 0.27; §4.3).
- On the standard full-collection TREC DL passage task (97 queries), the best cross-encoder (minilm-l12-ce, nDCG@10 0.745) leads the best bi-encoder (bge-base, 0.709) by +0.036; on TREC DL documents (FirstP) the best cross-encoder (gte-reranker-modernbert, 0.648) leads the best bi-encoder (e5-base, 0.643) by +0.004.
- Across all 13 BEIR sets, the best bi-encoder is qwen3-embedding-0.6b (0.536) and the best cross-encoder qwen3-reranker-0.6b (0.552); BM25 on the same pools scores 0.406, and every model beats it.
- Transfer ratio (BEIR gain over BM25 ÷ in-domain gain over BM25), by group: MS MARCO only bi-encoders -0.16; MS MARCO only cross-encoders 0.13; broad bi-encoders 0.29; broad cross-encoders 0.27. A ratio near 1 means the in-domain gain carries over to new collections.
- How well the in-domain ranking of models predicts their ranking elsewhere (Kendall τ against TREC DL 2019+2020): BEIR-13 τ = +0.28; BRIGHT τ = -0.12; FreshStack τ = -0.24; NevIR τ = +0.33; TREC DL documents τ = +0.39.
- One typo per query costs bi-encoders -9.1% nDCG@10 on average (7 models) and cross-encoders -8.8% (8 models), on identical candidates.
- With the same ModernBERT-base backbone, data and hard negatives, the cross-encoder reaches dev MRR@10 0.599 vs the bi-encoder's 0.510: architecture alone is worth +0.089.
- The same comparison on a decoder LLM: Qwen3-0.6B trained by us as a bi-encoder reaches dev MRR@10 0.563 and as a cross-encoder 0.581 (+0.018), against +0.089 for ModernBERT.
- Over three training seeds, dev MRR@10 is 0.515 ± 0.005 for our bi-encoder and 0.593 ± 0.011 for our cross-encoder: the cross − bi gap (+0.078 ± 0.015) is far larger than the seed-to-seed spread.
- Fine-tuning published models on our split changes dev MRR@10 by -0.004 (ft-bge-base), -0.013 (ft-e5-base), -0.006 (ft-minilm-l12-ce), -0.012 (ft-gte-reranker-modernbert), -0.003 (ft-bge-reranker-base).
- Reranking 100 candidates takes from 36 ms (tinybert-ce) to 2444 ms (qwen3-reranker-0.6b) per query.
- Late interaction (ColBERTv2, comparison 11) lies between the best bi-encoder and the best cross-encoder on 3 of 9 collection groups, below both on TREC DL documents, FirstP, BEIR, 13 sets (mean), BRIGHT, 12 tasks (mean), FreshStack (mean, alpha-nDCG@10), BRIGHT long documents, FirstP (mean), TREC DL 2019+2020 with one typo. On TREC DL 2019+2020 it scores 0.731 against 0.707 (best bi) and 0.743 (best cross); on the 13 BEIR sets 0.481 against 0.536 and 0.552. With stored token vectors it reranks 100 candidates in 16 ms per query (T4).

## References

[1] R. Nogueira and K. Cho. Passage Re-ranking with BERT. arXiv:1901.04085, 2019.  
[2] V. Karpukhin et al. Dense Passage Retrieval for Open-Domain Question Answering. EMNLP 2020.  
[3] N. Reimers and I. Gurevych. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP 2019.  
[4] N. Thakur et al. BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS Datasets and Benchmarks 2021.  
[5] N. Craswell et al. Overview of the TREC 2019 Deep Learning Track. TREC 2019; and Overview of the TREC 2020 Deep Learning Track. TREC 2020.  
[6] P. Bajaj et al. MS MARCO: A Human Generated MAchine Reading COmprehension Dataset. arXiv:1611.09268, 2016.  
[7] Z. Dai and J. Callan. Deeper Text Understanding for IR with Contextual Neural Language Modeling (FirstP/MaxP). SIGIR 2019.  
[8] G. Rosa et al. In Defense of Cross-Encoders for Zero-Shot Retrieval. arXiv:2212.06121, 2022.  
[9] H. Su et al. BRIGHT: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval. ICLR 2025.  
[10] N. Thakur et al. FreshStack: Building Realistic Benchmarks for Evaluating Retrieval on Technical Documents. 2025.  
[11] O. Weller et al. NevIR: Negation in Neural Information Retrieval. EACL 2024.  
[12] S. Zhuang and G. Zuccon. Dealing with Typos for BERT-based Passage Retrieval and Ranking. EMNLP 2021.  
[13] L. Wang et al. Text Embeddings by Weakly-Supervised Contrastive Pre-training (E5). arXiv:2212.03533, 2022.  
[14] S. Xiao et al. C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE). SIGIR 2024.  
[15] B. Warner et al. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (ModernBERT). arXiv:2412.13663, 2024.  
[16] Y. Zhang et al. Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models. arXiv:2506.05176, 2025.  
[17] W. Sun et al. Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents (RankGPT). EMNLP 2023.  
[18] W. Wang et al. MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. NeurIPS 2020.  

## Reproducing

See `README.md`: every table is regenerated from the run files by `baseline report`; each comparison folder holds its own `run.sh`.

### Bar to beat for LayaRanker

The best baseline on each collection's headline metric. The main project has to stay above these.

| Collection | Metric | Best baseline | Model |
|---|---|---|---|
| msmarco-dev | mrr@10 | 0.636 | bge-reranker-base |
| trec-dl19 | ndcg@10 | 0.746 | minilm-l12-ce |
| trec-dl20 | ndcg@10 | 0.750 | bge-reranker-base |
| scifact | ndcg@10 | 0.747 | gte-reranker-modernbert |
| nfcorpus | ndcg@10 | 0.361 | qwen3-reranker-0.6b |
| trec-covid | ndcg@10 | 0.839 | qwen3-reranker-0.6b |
| webis-touche2020 | ndcg@10 | 0.365 | bm25 |
| dbpedia-entity | ndcg@10 | 0.416 | ft-gte-reranker-modernbert |
| BRIGHT (12-task average) | ndcg@10 | 0.170 | qwen3-embedding-0.6b |
| FreshStack (5-domain average) | alpha-ndcg@10 | 0.289 | qwen3-embedding-0.6b |
| BRIGHT documents (8-task average) | ndcg@10 | 0.339 | bge-base.maxp |
| NevIR | pairwise accuracy | 0.471 | gte-reranker-modernbert |
