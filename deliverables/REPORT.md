# Cross-Encoders vs Bi-Encoders: Retrieval Quality and Robustness Across Collections

*NYU CS 6913 Web Search Engines · Project 16 · Phase 0 (baseline study)*  
*Mitran Ramesh Kumar and Sanchusri Kavitha Babu · built 2026-11-29*

## Abstract

We compare transformer bi-encoders and cross-encoders from the literature on MS MARCO passage ranking and measure how models trained on MS MARCO transfer to other collections: BEIR, the reasoning-intensive BRIGHT, the technical FreshStack, and the negation test NevIR. Every model reranks exactly the same BM25 top-100 candidates, so differences come from the encoder alone. We also train our own bi- and cross-encoder on identical data to isolate the architecture, an LLM-based reranker, and fine-tune published models on our data to separate training data from architecture.

Cross-encoders win in domain (best vs best: +0.031 dev MRR@10), but the lead does not hold everywhere. Out of domain (best cross-encoder minus best bi-encoder): BEIR +0.009, BRIGHT -0.021, FreshStack -0.048, long documents -0.007, NevIR negation +0.282. A bi-encoder is best on BRIGHT, FreshStack, long documents (bge-base); cross-encoders keep the lead on BEIR, NevIR negation. For both architectures, models trained only on MS MARCO transfer worst (transfer ratio: MS MARCO only bi -0.16; MS MARCO only cross 0.13; broad bi 0.26; broad cross 0.20; §4.3).

## 1. The task

> *"compare the retrieval quality of different transformer-based cross-encoders and bi-encoders on standard datasets… identify a handful of encoders in the literature, download the software for them, and execute them on your data… evaluate to what degree encoders trained on one dataset, say MS MARCO, perform on another dataset, say BEIR… and see which methods are more robust."*

| Course text | Where it is answered |
|---|---|
| Compare cross- and bi-encoders on standard datasets | §4.1 (MS MARCO dev, TREC DL 2019/2020) |
| A handful of encoders from the literature, run on our data | §2, 9 published models |
| Trained on MS MARCO, evaluated on BEIR | §4.2 (BEIR, BRIGHT, FreshStack, NevIR) |
| Which methods are more robust | §4.3 |
| Passage or document datasets | §4.5 (long documents) |
| Train your own encoder (recent LLM architecture) | §4.6 |

## 2. Encoders

Four bi-encoders and five cross-encoders, chosen so that each family has models trained **only on MS MARCO** and models trained on **broad multi-source data** (this split is what the robustness analysis compares). All load from the authors' released weights; our scores match each model card's official `sentence-transformers` loader (Spearman 1.000 on 50 TREC DL pairs per model).

| Key | Model | Type | Params (M) | Training data |
|---|---|---|---|---|
| msmarco-minilm-bi | sentence-transformers/msmarco-MiniLM-L6-cos-v5 | bi | 23 | MS MARCO only |
| bge-small | BAAI/bge-small-en-v1.5 | bi | 33 | broad |
| bge-base | BAAI/bge-base-en-v1.5 | bi | 109 | broad |
| e5-base | intfloat/e5-base-v2 | bi | 109 | broad |
| tinybert-ce | cross-encoder/ms-marco-TinyBERT-L2-v2 | cross | 4 | MS MARCO only |
| minilm-l6-ce | cross-encoder/ms-marco-MiniLM-L6-v2 | cross | 23 | MS MARCO only |
| minilm-l12-ce | cross-encoder/ms-marco-MiniLM-L12-v2 | cross | 33 | MS MARCO only |
| bge-reranker-base | BAAI/bge-reranker-base | cross | 278 | broad |
| gte-reranker-modernbert | Alibaba-NLP/gte-reranker-modernbert-base | cross | 149 | broad |

## 3. Experimental setup

- **Candidates:** BM25 (k1 1.2, b 0.75) retrieves the top 100 per query; every encoder reranks exactly those. Bi-encoders are also tested as first-stage retrievers over the full corpus (§4.4).
- **MS MARCO:** the course's 1M-passage subset, 1,000 dev queries (MRR@10), TREC DL 2019 (43 queries) and 2020 (54), nDCG@10/100 and MAP.
- **Transfer:** BEIR SciFact, NFCorpus, TREC-COVID, Touché-2020, DBPedia-Entity; BRIGHT (12 tasks); FreshStack (5 domains, α-nDCG@10); NevIR (pairwise accuracy). ClueWeb09 needs a paid licence and is not used.
- **Significance:** paired bootstrap over queries, 95% intervals.
- **Hardware:** Kaggle T4 ×2 for all GPU work; scoring on CPU.

## 4. Results

### 4.1 In-domain: MS MARCO and TREC DL

In domain, the best cross-encoder (bge-reranker-base, dev MRR@10 0.635) beats the best bi-encoder (e5-base, 0.605) by +0.031, and every model beats BM25 (0.398) on the same 100 candidates.

#### MS MARCO and TREC DL (1M course subset)

| System | Dev MRR@10 | Dev MAP | DL19 nDCG@10 | DL19 nDCG@100 | DL19 MAP | DL20 nDCG@10 | DL20 nDCG@100 | DL20 MAP |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.398 | 0.400 | 0.452 | 0.534 | 0.248 | 0.491 | 0.510 | 0.272 |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.565 | 0.560 | 0.690 | 0.599 | 0.354 | 0.640 | 0.579 | 0.376 |
| bge-small (bi, 33M, broad) | 0.591 | 0.587 | 0.702 | 0.610 | 0.365 | 0.687 | 0.599 | 0.415 |
| bge-base (bi, 109M, broad) | 0.598 | 0.594 | 0.724 | 0.617 | 0.377 | 0.693 | 0.602 | 0.415 |
| e5-base (bi, 109M, broad) | 0.604 | 0.600 | 0.696 | 0.613 | 0.378 | 0.708 | 0.607 | 0.432 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.590 | 0.585 | 0.695 | 0.611 | 0.374 | 0.655 | 0.588 | 0.387 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.633 | 0.627 | 0.736 | 0.624 | 0.402 | 0.729 | 0.614 | 0.435 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.634 | 0.628 | **0.746** | **0.629** | **0.411** | 0.729 | 0.614 | 0.438 |
| bge-reranker-base (cross, 278M, broad) | **0.636** | **0.629** | 0.734 | 0.619 | 0.401 | **0.750** | **0.616** | **0.447** |
| gte-reranker-modernbert (cross, 149M, broad) | 0.624 | 0.619 | 0.721 | 0.619 | 0.400 | 0.710 | 0.607 | 0.418 |

#### Best cross-encoder vs best bi-encoder (paired bootstrap, 95% interval)

| Collection | Metric | Cross vs bi | Mean difference | 95% interval |
|---|---|---|---|---|
| msmarco-dev | mrr@10 | bge-reranker-base vs e5-base | +0.031 | [0.014, 0.047] |
| trec-dl19 | ndcg@10 | minilm-l12-ce vs bge-base | +0.022 | [-0.003, 0.049] |
| trec-dl20 | ndcg@10 | bge-reranker-base vs e5-base | +0.042 | [0.011, 0.075] |

### 4.2 Transfer to other collections

On BEIR (5 collections, nDCG@10), the best bi-encoder is bge-base (0.500) and the best cross-encoder gte-reranker-modernbert (0.510); BM25 scores 0.437. msmarco-minilm-bi falls below BM25 (0.406).

On BRIGHT (12 reasoning-intensive tasks, nDCG@10), the best model is bge-base (0.155); BM25 scores 0.113.

On FreshStack (5 technical domains, α-nDCG@10), the best model is bge-base (0.240); BM25 scores 0.216.

On NevIR (negation; pairwise accuracy), the best model is gte-reranker-modernbert (0.471).

#### BEIR (nDCG@10)

| System | SciFact | NFCorpus | TREC-COVID | Touché | DBPedia | Average |
|---|---|---|---|---|---|---|
| BM25 | 0.660 | 0.307 | 0.580 | **0.365** | 0.273 | 0.437 |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.553 | 0.302 | 0.637 | 0.241 | 0.299 | 0.406 |
| bge-small (bi, 33M, broad) | 0.708 | 0.339 | 0.760 | 0.292 | 0.377 | 0.495 |
| bge-base (bi, 109M, broad) | 0.727 | **0.347** | 0.768 | 0.284 | 0.376 | 0.501 |
| e5-base (bi, 109M, broad) | 0.704 | 0.346 | 0.741 | 0.296 | 0.387 | 0.495 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.667 | 0.330 | 0.666 | 0.229 | 0.361 | 0.451 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.678 | 0.343 | 0.701 | 0.272 | **0.413** | 0.481 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.678 | 0.324 | 0.713 | 0.270 | 0.411 | 0.479 |
| bge-reranker-base (cross, 278M, broad) | 0.701 | 0.307 | 0.648 | 0.282 | 0.390 | 0.466 |
| gte-reranker-modernbert (cross, 149M, broad) | **0.747** | 0.337 | **0.772** | 0.301 | 0.392 | **0.510** |

#### BRIGHT (nDCG@10, excluded ids removed)

| System | StackExchange | Coding | Theorem | Average (12) |
|---|---|---|---|---|
| BM25 | 0.106 | 0.198 | 0.071 | 0.113 |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.102 | 0.146 | 0.062 | 0.099 |
| bge-small (bi, 33M, broad) | 0.159 | 0.198 | 0.084 | 0.147 |
| bge-base (bi, 109M, broad) | **0.164** | **0.231** | 0.084 | **0.155** |
| e5-base (bi, 109M, broad) | 0.149 | 0.184 | 0.092 | 0.141 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.136 | 0.179 | 0.064 | 0.126 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.140 | 0.224 | 0.051 | 0.132 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.089 | 0.145 | 0.033 | 0.084 |
| bge-reranker-base (cross, 278M, broad) | 0.106 | 0.137 | 0.060 | 0.100 |
| gte-reranker-modernbert (cross, 149M, broad) | 0.134 | 0.194 | **0.095** | 0.134 |

#### FreshStack (official nugget metrics, average of 5 domains)

| System | α-nDCG@10 | Coverage@20 | Recall@50 | α-nDCG@10 angular | α-nDCG@10 godot | α-nDCG@10 langchain | α-nDCG@10 laravel | α-nDCG@10 yolo |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.216 | 0.464 | 0.307 | 0.279 | 0.125 | 0.196 | 0.307 | 0.175 |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.163 | 0.404 | 0.276 | 0.197 | 0.104 | 0.190 | 0.215 | 0.110 |
| bge-small (bi, 33M, broad) | 0.235 | 0.498 | 0.312 | 0.256 | 0.175 | **0.229** | 0.304 | **0.210** |
| bge-base (bi, 109M, broad) | **0.241** | 0.530 | **0.322** | **0.298** | **0.177** | 0.228 | **0.316** | 0.183 |
| e5-base (bi, 109M, broad) | 0.231 | **0.531** | 0.320 | 0.279 | 0.153 | 0.214 | 0.313 | 0.193 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.169 | 0.419 | 0.270 | 0.215 | 0.136 | 0.185 | 0.191 | 0.117 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.168 | 0.423 | 0.277 | 0.218 | 0.141 | 0.185 | 0.197 | 0.098 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.126 | 0.377 | 0.252 | 0.163 | 0.117 | 0.118 | 0.138 | 0.095 |
| bge-reranker-base (cross, 278M, broad) | 0.139 | 0.396 | 0.274 | 0.172 | 0.097 | 0.130 | 0.183 | 0.114 |
| gte-reranker-modernbert (cross, 149M, broad) | 0.192 | 0.459 | 0.304 | 0.215 | 0.138 | 0.214 | 0.220 | 0.175 |

#### NevIR negation (pairwise accuracy; random = 0.25)

| System | Pairwise accuracy |
|---|---|
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.069 |
| bge-small (bi, 33M, broad) | 0.156 |
| bge-base (bi, 109M, broad) | 0.174 |
| e5-base (bi, 109M, broad) | 0.189 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.132 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.156 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.004 |
| bge-reranker-base (cross, 278M, broad) | 0.322 |
| gte-reranker-modernbert (cross, 149M, broad) | **0.471** |

### 4.3 Which methods are more robust

Cross-encoders win in domain (best vs best: +0.031 dev MRR@10), but the lead does not hold everywhere. Out of domain (best cross-encoder minus best bi-encoder): BEIR +0.009, BRIGHT -0.021, FreshStack -0.048, long documents -0.007, NevIR negation +0.282. A bi-encoder is best on BRIGHT, FreshStack, long documents (bge-base); cross-encoders keep the lead on BEIR, NevIR negation. For both architectures, models trained only on MS MARCO transfer worst (transfer ratio: MS MARCO only bi -0.16; MS MARCO only cross 0.13; broad bi 0.26; broad cross 0.20; §4.3).

Transfer ratio (BEIR gain over BM25 ÷ in-domain gain over BM25), by group: MS MARCO only bi-encoders -0.16; MS MARCO only cross-encoders 0.13; broad bi-encoders 0.26; broad cross-encoders 0.20. A ratio near 1 means the in-domain gain carries over to new collections.

#### Robustness: in-domain vs out-of-domain

Gain over BM25 on the same pools. In-domain = mean nDCG@10 over DL19 and DL20; out-of-domain = BEIR average nDCG@10. A transfer ratio near 1 means the in-domain gain carries over.

| System | In-domain nDCG@10 | BEIR nDCG@10 | Gain in-domain | Gain on BEIR | Transfer ratio |
|---|---|---|---|---|---|
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.665 | 0.406 | 0.193 | -0.031 | -0.16 |
| bge-small (bi, 33M, broad) | 0.695 | 0.495 | 0.223 | 0.058 | 0.26 |
| bge-base (bi, 109M, broad) | 0.708 | 0.501 | 0.237 | 0.063 | 0.27 |
| e5-base (bi, 109M, broad) | 0.702 | 0.495 | 0.230 | 0.058 | 0.25 |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.675 | 0.451 | 0.204 | 0.014 | 0.07 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.733 | 0.481 | 0.261 | 0.044 | 0.17 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.737 | 0.479 | 0.266 | 0.042 | 0.16 |
| bge-reranker-base (cross, 278M, broad) | 0.742 | 0.466 | 0.271 | 0.029 | 0.11 |
| gte-reranker-modernbert (cross, 149M, broad) | 0.716 | 0.510 | 0.244 | 0.073 | 0.30 |

##### By training data and architecture

| Group | Models | Mean transfer ratio |
|---|---|---|
| MS MARCO-only training, bi-encoders | 1 | -0.16 |
| MS MARCO-only training, cross-encoders | 3 | 0.13 |
| Broad training, bi-encoders | 3 | 0.26 |
| Broad training, cross-encoders | 2 | 0.20 |

### 4.4 Bi-encoders as first-stage retrievers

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

### 4.5 Documents: FirstP vs MaxP

On BRIGHT long documents (FirstP, nDCG@10), the best model is bge-base (0.304); BM25 scores 0.277.

#### BRIGHT long documents (8 tasks, nDCG@10)

FirstP truncates each document to the model's input limit. MaxP scores the first four 200-word windows and keeps the best; it is run for one or two models of each kind (n/a for the rest), since each document costs four model passes.

| System | FirstP | MaxP |
|---|---|---|
| BM25 | 0.277 | n/a |
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | 0.219 | n/a |
| bge-small (bi, 33M, broad) | 0.297 | n/a |
| bge-base (bi, 109M, broad) | **0.304** | **0.339** |
| e5-base (bi, 109M, broad) | 0.290 | n/a |
| ours-modernbert-bi (ours, bi, 149M) | 0.218 | n/a |
| ft-bge-base (bi, 109M, fine-tuned by us) | 0.301 | **0.339** |
| ft-e5-base (bi, 109M, fine-tuned by us) | 0.296 | n/a |
| tinybert-ce (cross, 4M, MS MARCO only) | 0.241 | n/a |
| minilm-l6-ce (cross, 23M, MS MARCO only) | 0.297 | n/a |
| minilm-l12-ce (cross, 33M, MS MARCO only) | 0.210 | 0.215 |
| bge-reranker-base (cross, 278M, broad) | 0.181 | 0.205 |
| gte-reranker-modernbert (cross, 149M, broad) | 0.278 | n/a |
| ours-modernbert-ce (ours, cross, 149M) | 0.172 | 0.195 |
| ours-qwen3-ce (ours, cross, 596M) | 0.276 | n/a |
| ft-minilm-l12-ce (cross, 33M, fine-tuned by us) | 0.191 | 0.190 |
| ft-gte-reranker-modernbert (cross, 149M, fine-tuned by us) | 0.260 | n/a |
| ft-bge-reranker-base (cross, 278M, fine-tuned by us) | 0.182 | 0.206 |

### 4.6 Our own encoders

With the same ModernBERT-base backbone, data and hard negatives, the cross-encoder reaches dev MRR@10 0.599 vs the bi-encoder's 0.510: architecture alone is worth +0.089.

#### Same backbone, same data: bi-encoder vs cross-encoder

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

#### Our encoders against the best published model

| Measure | Best published | ours-modernbert-bi | ours-modernbert-ce | ours-qwen3-ce |
|---|---|---|---|---|
| MS MARCO dev MRR@10 | 0.636 (bge-reranker-base) | 0.510 | 0.599 | 0.581 |
| TREC DL19 nDCG@10 | 0.746 (minilm-l12-ce) | 0.658 | 0.683 | 0.714 |
| TREC DL20 nDCG@10 | 0.750 (bge-reranker-base) | 0.610 | 0.674 | 0.689 |
| BEIR average nDCG@10 | 0.510 (gte-reranker-modernbert) | 0.413 | 0.474 | 0.494 |
| BRIGHT average nDCG@10 | 0.155 (bge-base) | 0.107 | 0.098 | 0.121 |
| FreshStack average α-nDCG@10 | 0.241 (bge-base) | 0.182 | 0.107 | 0.223 |

### 4.7 Published models fine-tuned on our data

Fine-tuning published models on our split changes dev MRR@10 by -0.004 (ft-bge-base), -0.013 (ft-e5-base), -0.006 (ft-minilm-l12-ce), -0.012 (ft-gte-reranker-modernbert), -0.003 (ft-bge-reranker-base).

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

### 4.8 Cost

Reranking 100 candidates takes from 36 ms (tinybert-ce) to 480 ms (gte-reranker-modernbert) per query.

#### Reranking 100 BM25 candidates, one query at a time (TREC DL 2019)

Models we fine-tuned (comparison 07) keep the released architecture and input limit, so they cost the same as the released row. Cross-encoders read each query with each passage, so passage vectors cannot be stored (n/a).

| System | Device | ms / query | p95 ms | ms with stored passage vectors | GPU memory (MB) |
|---|---|---|---|---|---|
| msmarco-minilm-bi (bi, 23M, MS MARCO only) | cuda | 62.8 | 80.3 | 4.7 | 236 |
| bge-small (bi, 33M, broad) | cuda | 93.8 | 118.4 | 7.9 | 257 |
| bge-base (bi, 109M, broad) | cuda | 205.5 | 250.3 | 8.1 | 585 |
| e5-base (bi, 109M, broad) | cuda | 215.0 | 257.9 | 8.3 | 588 |
| ours-modernbert-bi (ours, bi, 149M) | cuda | 494.5 | 599.6 | 17.9 | 799 |
| tinybert-ce (cross, 4M, MS MARCO only) | cuda | 35.7 | 41.1 | n/a | 86 |
| minilm-l6-ce (cross, 23M, MS MARCO only) | cuda | 63.0 | 82.0 | n/a | 247 |
| minilm-l12-ce (cross, 33M, MS MARCO only) | cuda | 96.1 | 122.3 | n/a | 268 |
| bge-reranker-base (cross, 278M, broad) | cuda | 231.7 | 274.7 | n/a | 971 |
| gte-reranker-modernbert (cross, 149M, broad) | cuda | 479.6 | 585.9 | n/a | 827 |
| ours-modernbert-ce (ours, cross, 149M) | cuda | 541.7 | 665.6 | n/a | 826 |
| ours-qwen3-ce (ours, cross, 596M) | cuda | 2185.5 | 2808.9 | n/a | 5526 |

## 5. Limitations

- MS MARCO judges about one passage per query, so unjudged relevant passages count as misses; TREC DL's dense judgments are the more reliable in-domain measure.
- All models rerank BM25's top 100: recall lost by BM25 caps every reranker (§4.4 quantifies it).
- BRIGHT and FreshStack stand in for ClueWeb09, which needs a paid licence.
- Latency is measured on a Kaggle T4, one query at a time.

## 6. Conclusion

- Cross-encoders win in domain (best vs best: +0.031 dev MRR@10), but the lead does not hold everywhere. Out of domain (best cross-encoder minus best bi-encoder): BEIR +0.009, BRIGHT -0.021, FreshStack -0.048, long documents -0.007, NevIR negation +0.282. A bi-encoder is best on BRIGHT, FreshStack, long documents (bge-base); cross-encoders keep the lead on BEIR, NevIR negation. For both architectures, models trained only on MS MARCO transfer worst (transfer ratio: MS MARCO only bi -0.16; MS MARCO only cross 0.13; broad bi 0.26; broad cross 0.20; §4.3).
- On BEIR (5 collections, nDCG@10), the best bi-encoder is bge-base (0.500) and the best cross-encoder gte-reranker-modernbert (0.510); BM25 scores 0.437. msmarco-minilm-bi falls below BM25 (0.406).
- Transfer ratio (BEIR gain over BM25 ÷ in-domain gain over BM25), by group: MS MARCO only bi-encoders -0.16; MS MARCO only cross-encoders 0.13; broad bi-encoders 0.26; broad cross-encoders 0.20. A ratio near 1 means the in-domain gain carries over to new collections.
- As first-stage retrievers over the whole corpus, the best bi-encoder raises Recall@100 over BM25 on msmarco-dev by +0.163, trec-dl19 by +0.174, trec-dl20 by +0.171, scifact by +0.077, nfcorpus by +0.100, trec-covid by +0.044, webis-touche2020 by -0.093, dbpedia-entity by +0.136.
- With the same ModernBERT-base backbone, data and hard negatives, the cross-encoder reaches dev MRR@10 0.599 vs the bi-encoder's 0.510: architecture alone is worth +0.089.
- Fine-tuning published models on our split changes dev MRR@10 by -0.004 (ft-bge-base), -0.013 (ft-e5-base), -0.006 (ft-minilm-l12-ce), -0.012 (ft-gte-reranker-modernbert), -0.003 (ft-bge-reranker-base).
- Reranking 100 candidates takes from 36 ms (tinybert-ce) to 480 ms (gte-reranker-modernbert) per query.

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
| nfcorpus | ndcg@10 | 0.347 | bge-base |
| trec-covid | ndcg@10 | 0.802 | ft-gte-reranker-modernbert |
| webis-touche2020 | ndcg@10 | 0.365 | bm25 |
| dbpedia-entity | ndcg@10 | 0.416 | ft-gte-reranker-modernbert |
| BRIGHT (12-task average) | ndcg@10 | 0.155 | bge-base |
| FreshStack (5-domain average) | alpha-ndcg@10 | 0.241 | bge-base |
| BRIGHT documents (8-task average) | ndcg@10 | 0.339 | bge-base.maxp |
| NevIR | pairwise accuracy | 0.471 | gte-reranker-modernbert |
