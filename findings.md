# Project 16 findings

Everything established for the candidate-aware reranker project up to 23 Nov 2026: what was measured, what the literature says, what was decided, and what is still open.

Every number is labelled as one of:

- **Measured:** we ran it on the course data or this Mac.
- **Published:** taken from a paper, model card or vendor page, with the source listed.
- **Estimate / projection:** an informed guess, to be replaced by a measurement.

Design pages (private until shared from each page's Share menu):

| Page | Link |
|---|---|
| Candidate-Aware Reranker review (decisions D1–D11) | https://claude.ai/artifact/2e9PQHucNKich6rRTm2ebG |
| LayaRanker Architecture v2 (proposal design, N1–N4, improvement ladder) | https://claude.ai/artifact/PeRHaxKr8GKsu1NR6NCvDq |
| LayaRanker Super (combined architecture) | https://claude.ai/artifact/1LdzzSE4cX86XEe2pNAFsB |
| LayaRanker Projections (expected results, charts) | https://claude.ai/artifact/NHC33tsDM7a4MDeBEqjgSc |
| **LayaRanker Final Architecture** (final flowchart + build pipeline by compute location) | https://claude.ai/artifact/Gbpag3Qj3LWUfhTwboDELN |

---

## 1. Data (measured)

### Course data

The course folder is the assignment 3 `data/` folder, `WS3/websearchengines-ps3/data`.

| File | Contents |
|---|---|
| `collection_subset.tsv` | 1,000,000 passages, `pid <tab> text` |
| `queries.dev.tsv` | dev query text (covers more queries than are judged) |
| `qrels.dev.tsv` | 1,073 judgments, 1,000 queries, 3 columns, binary |
| `queries.eval.tsv` | query text for both DL 2019 and DL 2020 |
| `qrels.eval.one.tsv` | TREC DL 2019: 9,260 judgments, 43 queries, graded 0–3 |
| `qrels.eval.two.tsv` | TREC DL 2020: 11,385 judgments, 54 queries, graded 0–3 |
| `*.h5` | course-provided 384-dimensional passage and query embeddings |

The course data contains **no MS MARCO training queries or training judgments**. We downloaded the official files from `msmarco.z22.web.core.windows.net` into `data/msmarco/`:

- `queries.train.tsv`: 808,731 queries
- `qrels.train.tsv`: 532,761 judgments over 502,939 queries

`data/` is a real folder holding symlinks to the course files plus `msmarco/`. It is git-ignored. The report should say that training judgments are the official MS MARCO ones, restricted to the 1M subset, because the proposal calls them "course-provided".

### Query splits

Seed 13.

| | Queries |
|---|---|
| Training queries with judgments | 502,939 |
| Judged positive not in the 1M corpus | 442,733 |
| Id overlap with dev / DL19 / DL20 | 0 |
| Normalized-text overlap removed | 5 |
| **Eligible** | **60,201** |
| train / val / calib | 20,000 / 1,000 / 1,000 |

After val and calib, about 58,200 eligible queries remain for training. The current build uses only 20,000 of them.

### BM25 index and retrieval

The index covers 1,000,000 passages, with 445,560 terms and 40,230,228 postings. It builds in 55.4 s, and retrieval takes about 16 ms per query (k1 1.2, b 0.75, top 100).

BM25 reproduces assignment 3 to four decimals on dev and DL19; DL20 Recall@100 reads 0.6173 against 0.6171.

Queries with at least one relevant passage in their BM25 top 100:

| Split | With a relevant passage in the top 100 |
|---|---|
| dev | 811 / 1,000 |
| DL19 (grade ≥ 2) | 42 / 43 |
| DL20 (grade ≥ 2) | 53 / 54 |
| train | 15,761 / 20,000 |
| val | 797 / 1,000 |
| calib | 797 / 1,000 |

### Training groups

32 passages per query: the retrieved positives plus hard negatives sampled from BM25 ranks 1–100.

- 15,761 groups; 4,239 queries (21.2%) skipped because BM25 retrieved no positive
- 504,284 pairs: 15,861 positives, **0 judged negatives**, 488,423 unjudged proxy negatives

Assignment 3 reference (course embeddings, dev): exact dense retrieval reaches Recall@100 0.937, and RRF fusion of BM25 with dense retrieval reaches 0.944, against 0.803 for BM25 alone.

---

## 2. Laya checkpoint (measured unless noted)

- **Repository:** `convaiinnovations/laya`, pinned revision `1c5edc17a7acd8701df6fc341c0d179f1c62c982`, Apache-2.0.
  - A newer unpinned revision (`fd4f9dbc…`, 19 Nov 2026) has a different file layout, so keep the pin.
- **Files at the pinned revision:** `encoder/config.json`, `tokenizer/`, and a combined `model.safetensors`, plus `multilingual/` and `typed-decisions/` subfolders. There is no root `config.json`.
- **Encoder config:** ModernBERT, hidden size 1024, 28 layers, 16 heads, intermediate size 2624, 8,192 maximum positions, global attention every 3rd layer, local window 128, vocabulary 50,368, cls / sep / pad ids 50281 / 50282 / 50283.
  - The card gives a 512-token context for English and a 192-token head budget.
- **`model.safetensors`:** 206 tensors, 421,293,830 parameters, mostly fp16.
  - `encoder.*`: 170 tensors. This is the backbone.
  - `head.*` (24), `scorer.*` (6), `act_head.*` (4), `type_emb`, `temperature`: Laya's own decision head, which we discard.
- **Loader verified:** all 170 backbone tensors map with matching shapes. The tokenizer's pair template is `[CLS] q [SEP] p [SEP]`. The full weights load in 39 s.
- **Speed on the Apple M5 (MPS):**

| Measure | Value |
|---|---|
| Inference | 21 pairs/s (fp16 and bf16 the same) |
| LoRA training (r16, 7.2M trainable parameters) | about 8 s per step of 32 pairs (6–7 pairs/s in the benchmark) |
| Memory while training | 2.1 GiB |

- **Fine-tuning smoke test on real data, 20 steps:**
  - Listwise loss fell from 2.83 to 0.76. Chance level is ln 16 = 2.77.
  - Validation MRR@10 was 0.136 on 20 queries, which says nothing about final quality.

---

## 3. Baselines (measured)

All rerankers score the same BM25 top-100 pools from the 1M corpus. Relevance thresholds: MS MARCO grade ≥ 1; TREC DL grade ≥ 2 for binary measures, original grades for nDCG.

| Split | System | MRR@10 | nDCG@10 | nDCG@100 | MAP | Recall@100 |
|---|---|---|---|---|---|---|
| dev | BM25 | 0.398 | 0.445 | 0.487 | 0.400 | 0.803 |
| dev | BGE-small-en-v1.5 (bi-encoder) | 0.591 | 0.625 | 0.639 | 0.587 | 0.803 |
| dev | ms-marco-MiniLM-L6-v2 (cross-encoder) | **0.634** | **0.666** | **0.672** | **0.628** | 0.803 |
| dev | Pool ceiling (perfect reorder) | 0.811 | 0.805 | 0.805 | 0.803 | 0.803 |
| DL19 | BM25 | 0.607 | 0.452 | 0.534 | 0.249 | 0.554 |
| DL19 | BGE-small | 0.851 | 0.702 | 0.610 | 0.365 | 0.554 |
| DL19 | MiniLM-L6 | **0.876** | **0.737** | **0.624** | **0.402** | 0.554 |
| DL19 | Pool ceiling | 0.977 | 0.927 | 0.688 | 0.554 | 0.554 |
| DL20 | BM25 | 0.628 | 0.491 | 0.511 | 0.272 | 0.617 |
| DL20 | BGE-small | 0.832 | 0.687 | 0.599 | 0.415 | 0.617 |
| DL20 | MiniLM-L6 | **0.856** | **0.730** | **0.614** | **0.435** | 0.617 |
| DL20 | Pool ceiling | 0.982 | 0.918 | 0.681 | 0.617 | 0.617 |

Paired bootstrap, 95% intervals:

| Comparison | dev MRR@10 | dev nDCG@10 | DL19 nDCG@10 | DL20 nDCG@10 |
|---|---|---|---|---|
| BGE vs BM25 | +0.193 [0.168, 0.217] | +0.179 [0.157, 0.201] | +0.250 [0.188, 0.316] | +0.197 [0.130, 0.265] |
| MiniLM vs BM25 | +0.236 [0.212, 0.259] | +0.221 [0.200, 0.241] | +0.285 [0.224, 0.350] | +0.239 [0.176, 0.305] |
| MiniLM vs BGE | +0.043 [0.027, 0.060] | +0.041 [0.029, 0.055] | +0.035 [0.015, 0.053] | +0.043 [0.019, 0.068] |

MiniLM's MRR@10 lead over BGE on DL19 is +0.025 [−0.038, 0.092], and on DL20 +0.024 [−0.029, 0.077]. Neither excludes zero.

**Detectable differences:** dev resolves about 0.015 MRR@10. DL19 and DL20 need about 0.05.

Latency on the Apple M5, one query at a time, 100 candidates:

| System | Mean | p95 |
|---|---|---|
| BM25 retrieval | 16 ms | — |
| BGE, passages encoded at query time | 705 ms | 1,048 ms |
| BGE, stored passage vectors (query encoding + 100 dot products) | 7.3 ms | 8.4 ms |
| MiniLM-L6 | 371 ms | 556 ms |
| Laya backbone at 21 pairs/s | ≈ 4.8 s (estimate) | — |

Results are in `work/results/` (`metrics.{dev,dl19,dl20}.json`, `timings/`) and run files in `work/runs/`.

---

## 4. Code (measured: 26 tests passing)

The package lives in `src/rerank/`, and the README's "Code architecture" section has the full module map and commands. Built so far:

- BM25 index, query splits, candidate pools and training groups
- Laya loader (prefix-matching on `encoder.`), pair encoder, and a feature cache
- Pointwise, candidate-aware and equal-size control heads; my own LoRA module
- Losses: BCE, listwise CE, RankNet, Plackett–Luce REINFORCE
- Frozen-feature trainer and LoRA fine-tuner (`rerank finetune`)
- Platt calibration; metrics matching trec_eval, plus Brier, reliability and paired bootstrap
- BGE and MiniLM baselines with latency timing; shuffle and depth stability tests

Environment: Python 3.12 venv, torch 2.15, transformers 5.24. `RERANK_DEVICE` overrides the device choice.

---

## 5. Decision models: the landscape (published)

| Term | What it is | Key facts |
|---|---|---|
| **System One model** | TypeSafe's name for fast models that make typed decisions | Unstructured input in, "typed probabilistic decisions out"; no text generation |
| **Jev** (TypeSafe) | The first System One model | Announced 15 Sep 2026, early access. Up to 255 options per question, 70–500 ms per call. $0.042 per million input tokens, output free. 32k context, text only (per Cloudflare). Architecture not disclosed. |
| **RLCD** | Reinforcement Learning for Calibrated Decisions | In Laya's version: Gaussian noise on the logits for exploration; reward is a strictly proper scoring rule (log + spherical, plus ranked probability score for ordinal questions); REINFORCE with a group-mean baseline ("GRPO-style") |
| **Laya** (Convai Innovations) | Open decision model, Apache-2.0 | ModernBERT-large 395M + decision head = 421M, about 33 ms per pass. Card: ECE 0.081 vs Jev 0.246 (third-party figures); typed-decision accuracy 0.766 fine-tuned vs 0.362 base; Banking77 0.425 vs Jev 0.870 |
| **Gemini Decisions API** | Google's hosted decision endpoint, model `gemini-decision-1` | Launched 11 Nov 2026. Text, images, audio, video and PDF up to 256K tokens. Question types `noul`, `choice` (2–255) and `score`; up to 1,000 questions per call; 150–250 ms. $0.10 per million input tokens, output free. `client.decisions.create()` |
| **Clef / Clef-flash** (Cloudflare) | Open decision models, Apache-2.0, released 1 Oct 2026 | Frozen Qwen3.8-27B / Qwen3.5-9B with rank-256 LoRA and a routing head. Label-smoothed CE + Brier, with RLCD as a secondary target. Median latency: Clef 209.3 ms, Clef-flash 38.8, Jev 524.1, Laya 5.8. API-compatible with Jev. |
| **Decision API** | General name for these endpoints | `POST /v1/systemone` (TypeSafe protocol), `/v1/decisions` (OpenAI format). "Decision mode" is one gateway's label, not a standard term. |

None of these APIs has a ranking question type. That gap is the motivation for our `rank` type (section 9).

---

## 6. Prior work on rerankers (published)

### DecisionRank (Wu et al., Meta & Purdue, 30 Oct 2026)

[arXiv 2610.42128](https://arxiv.org/abs/2610.42128). The closest prior work.

- **Models:** Qwen3 students of 1.7B–8B, distilled from a Qwen3.8-27B teacher.
- **How it scores:** **all candidates packed into one prompt**; each passage's score is the first-token logit of its ID.
- **Training:**
  - RankNet on the teacher's sliding-window rankings (window 20, stride 10);
  - on-policy reverse-KL distillation over the student's top 20 (weight 0.1);
  - data: 10k MS MARCO queries plus 6k ReasonEmbed synthetic queries.
- **Results:**
  - 8B model: DL19 75.63, DL20 72.61, five-year DL average 64.34; BEIR (7 sets) 57.98; BRIGHT 36.86; R2MED 43.55.
  - All on the full 8.8M corpus, with DL passages truncated to 128 tokens.
- **Calibration:** pairwise ECE is measured afterwards; there is no calibration objective.
- **Not in the paper:** abstention, graded per-passage probabilities, a comparison with MiniLM.

### "System One Models Are Not Better Rerankers" (Dinzinger, Ghosh Dastidar & Granitzer, 23 Oct 2026)

[arXiv 2610.32318](https://arxiv.org/abs/2610.32318); outputs released at [KanishkaGD/decision-rerank](https://github.com/KanishkaGD/decision-rerank).

- **Ranking:**
  - Reranker fine-tuning beats decision fine-tuning by 5–29 nDCG@10 points from 0.6B to 9B; they tie at 27B. The recommendation: "If you need a reranker, fine-tune a reranker."
  - **Laya as released: average nDCG@10 43.5, against BM25 43.2** over 10 collections. Laya was run one passage per call, because its context is too short for all 100.
  - Set-Encoder-large averages 59.0 on the same collections.
  - **Packing all 100 candidates into one call ("joint" mode):** −12.2 nDCG@10 for Kev-0.6B and −13.0 for Kev-8B; about +1 at 27B. The states are about 13k tokens on TREC DL and 40k+ on BEIR.
- **Calibration** (TREC DL 2019–2023, grade ≥ 2):

| System | ECE | Brier |
|---|---|---|
| Jev (joint) | 0.075 | 0.127 |
| Kev-27B (joint) | 0.076 | 0.130 |
| Clef-27B (joint) | 0.091 | 0.139 |
| Their reranker, 9B | 0.111 | 0.157 |
| Laya (isolated) | 0.127 | 0.183 |
| Prism-9B | 0.242 | 0.183 |
| Qwen3-Reranker-8B | 0.257 | 0.238 |

- **Platt scaling fitted on MS MARCO dev backfires on TREC DL.** F1@0.5 for their 9B model fell from 46.6 to 6.9, because MS MARCO has about one relevant passage per query. In the paper's words, "A calibration holds only for the notion of relevance and the base rate it was fitted on."
- **Question wording matters:** a different phrasing changed ECE by 2–3×.
- **Their evaluation suite:** TREC DL 2019–2023 plus BEIR TREC-COVID, NFCorpus, SciFact, Touché and DBPedia. Metrics: ECE (15 bins), Brier, F1@0.5, threshold regret, count MAE.
- **Not in the paper:** graded relevance, candidate-aware heads, abstention.

### Other relevant work

| Work | Relevance to us |
|---|---|
| **Set-Encoder** (Schlatt et al., ECIR 2025) | Per-passage encoding with positions restarting at 0; [INT] tokens exchange information between passages; order-invariant. Matches leading listwise rerankers on TREC DL and handles 100 passages. Checkpoints: `webis/set-encoder-base` and `webis/set-encoder-large`. |
| **EBCAR** (Yuan et al.) | Attention across precomputed Contriever embeddings. 29.33 queries/s on an A100, but on DL21/22 it trails monoT5 (69.71 vs 80.98) and RankZephyr (83.96). No calibration. |
| **FIRST** (Reddy et al., EMNLP 2024) | Scores from first-token logits; a reproduction found 21–42% latency gains |
| **Permutation self-consistency** (Tang et al.) | Shuffle the candidates and aggregate the rankings, to fix order bias. CapCal (ACL 2026) offers a training-free alternative. |
| **ReasonEmbed** | Its ~82k synthetic samples are **built from BRIGHT's 12 corpora**, so using them contaminates BRIGHT evaluation |
| **SetRank** (2020), **Self-Calibrated Listwise Reranking**, **AcuRank** | Earlier set-based and calibrated listwise work |

---

## 7. Research decisions N1–N4

| # | Question | Evidence | Decision |
|---|---|---|---|
| N1 | Labels for the [SET] ("nothing relevant") head | MS MARCO has no judged non-relevant passages, and 94% of dev queries have one known relevant passage (Arabzadeh et al. 2021). RocketQA found about 70% of top-retrieved unlabelled passages were relevant. BERT's SQuAD 2.0 no-answer at [CLS] is a precedent for a null slot. | Pools with a judged positive get label 1. Pools without one get a **soft label from the teacher**, never a hard 0. Clean zeros come from **constructed empty pools**. Evaluate on **certified-empty DL pools** (passages judged below grade 2). The hard-label and product-rule versions run as comparisons. |
| N2 | Grade thresholds | Ranking losses don't produce calibrated scores; graded labels exist only in DL19/DL20. UMBRELA (an LLM assessor) reproduces TREC grades: Kendall τ > 0.87 for system rankings; DeepSeek V3 ≈ GPT-4o; NIST finds it more lenient. | **Grade about 20,000 calibration pairs with the UMBRELA prompt** on an open model, then fit the thresholds and graded targets on those. DL19/DL20 stay fully held out. Cross-fitting between DL19 and DL20 is only a check. |
| N3 | Choosing the relevance cut t | For calibrated probabilities, the optimal global threshold is **half the best achievable F1** (Lipton et al. 2014). Per-query expected F1 is the decision-theoretic optimum (Ye et al. 2012). Learned cutters (Choppy, AttnCut) did not beat a fixed k for LLM reranking. Conformal risk control can guarantee a minimum recall. | **Per-query expected-F1 cutoff** by default. Fixed top-10, a tuned global threshold, a learned cutter and a conformal cut run as comparisons. A tuned threshold near F1*/2 doubles as a calibration check. |
| N4 | Transfer scope | FreshStack: 5 domains, ≈670 queries, chunks up to 2,048 tokens; metrics α-nDCG@10, Coverage@20, Recall@50. BRIGHT: 1,384 queries, 12 sets, nDCG@10. NevIR: ≈1,380 test pairs, pairwise accuracy. SciFact: 300 queries. | **Run all four.** About 240,000 pairs at depth 100. NevIR's training split stays unused. |

---

## 8. Architecture decisions

**Rule from Mitran: nothing is optional.** Every improvement to accuracy or speed is built and run. It is kept only if it improves validation results, and a leave-one-out ablation (E10) reports what each one adds.

### Vector-level vs token-level interaction between candidates

- **Proposal match:** vector-level matches the proposal ("an additional self-attention module").
- **Speed, at equal model size:** vector-level is cheaper by about **100× in attention work** and **2–3× in total compute** (estimate). It grows linearly with the number of candidates; token-level grows quadratically.
- **Other factors:** vector-level keeps full passage length and is order-free by construction. It also fits Laya's 512-token training length, gives natural per-passage calibration and abstention, and parallelises.
- **Accuracy:**
  - Token-level has the higher ceiling, but the gap should be small: both designs already read query and passage together, and Set-Encoder matches packed rerankers.
  - Packing **hurt small models by 12–13 nDCG@10 points** in Dinzinger et al.
  - Token-level should help most on near-duplicates, negation (NevIR) and reasoning (BRIGHT).
- **Decision:** **vector-level is the core.** Token-level runs only on the top 20 as an ablation that must earn its cost.

### What is unique to us

As far as our searches found, no paper does all of this together:

- a decision-pretrained encoder, fine-tuned as a reranker;
- order-free candidate attention;
- **calibrated graded relevance distributions for each passage**;
- a **pool-level "nothing relevant" probability**;
- an **expected-F1 adaptive result count with abstention**.

The searches were not exhaustive. The candidate-attention mechanism on its own is **not** unique: SetRank, Set-Encoder and EBCAR all have a version of it.

### LayaRanker v2 (the proposal's design)

1. BM25 top-100 pools.
2. Laya pair encoder with LoRA.
3. Projection to 256 dimensions.
4. A learned [SET] token joins the candidate attention block, which has no position embeddings.
5. A shared ordinal head, P(gᵢ ≥ k) = σ(a·sᵢ + b − θₖ), plus a set head for P(any relevant).
6. Calibration.
7. Decision layer: expected-F1 cutoff and abstention.
8. Output: the `rank` answer.

### LayaRanker Super (the combined architecture)

| Stage | What it does | Source |
|---|---|---|
| Hybrid pool | BM25 + BGE fused, top 100. Full system only; controlled runs keep BM25 pools. | new |
| Stage 1, all 100 passages | Set-encoded Laya: [INT] tokens inside the layers + the late block with [SET] + graded and set heads | Set-Encoder + ours |
| Stage 2, top 20 | Packed word-level refiner; positions restart per passage; local attention kept inside each passage; a Laya or 1.7B–4B decoder version; graded and set heads at markers | DecisionRank + ours |
| Fusion and calibration, decision layer | Stage-2 scores for the top 20, stage-1 scores for ranks 21–100 | ours |

Training combines both recipes:

- **Teachers:** an LLM listwise teacher (sliding window 20/10), the cross-encoder ensemble, and UMBRELA grades.
- **Losses:** ordinal BCE, listwise CE, RankNet on the teacher's rankings, KL to the teacher, set BCE, plus on-policy reverse-KL for stage 2.
- **RLCD-style stage:** proper-score reward plus nDCG@10.
- **Data:** synthetic reasoning queries are generated **from the MS MARCO subset**, not from ReasonEmbed, to keep BRIGHT clean.

Ablations S1–S9: stage 2 vs none; [INT] on/off; late block on/off; Laya vs decoder; order handling; packed depth K; hybrid vs BM25 pools; teacher type; on-policy distillation on/off.

Rough compute per query relative to stage 1 (estimate):

| Configuration | Relative compute |
|---|---|
| MiniLM | ≈ 0.06× |
| Stage 1 | 1× |
| + Laya stage 2 | ≈ 1.25× |
| + 4B decoder stage 2 with 4 shuffles | ≈ 10× |
| DecisionRank 8B | ≈ 29× |

### Decisions from the first review page (D1–D11)

- **Adopted:** LoRA with full fine-tuning also tested (D3); Laya with a **mandatory comparison against plain ModernBERT-large** (D4); mixed group sizes 16–64 (D5); vector-level interaction (D9); graded output (D10); confidence = P(top result is relevant) (D11).
- **Changed:**
  - D6: missed positives are now inserted (ladder #3).
  - D7: sequence length 512 is tested, especially on long documents.
  - D8: the BM25 score becomes an input feature (ladder #6), and 2 attention blocks are tested.
- **Settled:**
  - D1: training moves to the GPU resources below.
  - D2: distillation is included as an extension; the labels-only model is the main result.

### Improvement ladder

Each item is applied in order and kept only if validation improves:

1. LoRA instead of a frozen backbone
2. all 58k eligible queries
3. inserted positives
4. dense hard negatives
5. mixed group sizes
6. BM25 score feature
7. two attention blocks
8. sequence length 512
9. distillation
10. full fine-tuning
11. RLCD-style stage
12. 3-seed ensemble
13. bf16, length buckets, unpadded flash attention
14. rerank depth chosen from the quality-vs-depth curve

---

## 9. The `rank` question type (design)

A new decision type next to `noul`, `choice` and `score`. The input is a query plus N results; every output comes from one logit sᵢ per result.

| Output | Formula | Trained by |
|---|---|---|
| `order` | sort by sᵢ | — |
| `p_relevant` per result | σ(a·sᵢ + b) | BCE (log score) |
| `p_best` across results | softmax(s/τ) | listwise CE (log score) |
| `p_above_next` | σ((sᵢ − sⱼ)/τ), consistent with Plackett–Luce | — |
| graded distribution | P(gᵢ ≥ k) = σ(a·sᵢ + b − θₖ) | ordinal BCE |
| `confidence` | P(top result is relevant) | — |

The project's main experiment becomes "`rank` vs N independent `noul` questions", that is, candidate-aware vs pointwise.

Packing all results into one sequence (Laya's `choice` style) doesn't scale: 100 results of about 80 tokens is about 8,000 tokens, against Laya's 512-token training length.

---

## 10. Projected results (estimate, not measured)

| System | Dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 |
|---|---|---|---|
| Laya frozen + head | 0.45–0.58 | 0.55–0.68 | 0.55–0.68 |
| Laya LoRA, pointwise | 0.58–0.65 | 0.68–0.75 | 0.67–0.74 |
| Laya LoRA, candidate-aware | 0.60–0.67 | 0.69–0.76 | 0.68–0.75 |
| + teacher distillation | 0.62–0.69 | 0.71–0.78 | 0.70–0.77 |
| + packed stage 2 | 0.62–0.70 | 0.71–0.79 | 0.70–0.78 |
| Super, hybrid pools (not controlled) | 0.66–0.74 | — | — |

| Calibration | Expected ECE |
|---|---|
| LayaRanker, raw | 0.08–0.15 |
| LayaRanker, calibrated at a matching base rate | 0.04–0.08 |

**Most likely outcome:**

- **Ranking:** about level with MiniLM (±0.03). A clear win probably needs distillation.
- **Calibration:** the clearest expected win.
- **Abstention and adaptive counts:** new, with no published number to compare against.

**Biggest risk:** Laya's decision pretraining may add nothing over plain ModernBERT-large, which would be a valid negative result.

---

## 11. Compute and budget (estimates)

### History of the estimate

- On the v2 page I wrote "more than 100 hours" on the Mac and "a day or two" on a cluster. **Both were far too low**, written before doing the arithmetic.
- The first worked estimate was ≈ 360 A100-80GB hours (request 450–500), with a minimum version of ≈ 150.
- The scope then grew: the nothing-optional rule, the LLM teacher over all queries, and the Super cascade.

### Full plan

| Resource | Needed | Ask for |
|---|---|---|
| A100-40GB GPU-hours | ≈ 450 | **550** (minimum version ≈ 180) |
| A100-80GB GPU-hours, if that's the hardware | ≈ 360 | 450–500 (minimum ≈ 150) |
| GPUs at the same time | 4, with at least 2 on one node | |
| Disk | ≈ 300–400 GB | |
| CPU RAM | ≥ 64 GB on one node | |
| Wall-clock time | ≈ 5–6 days | about a week |

A100-40GB breakdown in hours:

| Block | Hours |
|---|---|
| 27B teacher over ≈58k pools (2 GPUs or 4-bit) | 110 |
| UMBRELA grading + synthetic queries | 15 |
| Cross-encoder teacher scores | 2 |
| Stage 1 training | 205 |
| RLCD-style runs, including full-cascade RL | 45 |
| Stage 2 packed training | 48 |
| Evaluation | 22 |
| Margin | ≈ 100 |

RLCD is cheap because the sampling happens on the scores, not inside the backbone: one forward and backward pass per group, as in normal training.

### With Mitran's resources

Available: 200 hours of Kaggle GPU (2 × T4 per session) and 150 hours of A100-40GB.

- Kaggle: about 400 T4-hours, roughly 65 A100-equivalent hours. That covers cross-encoder scores, the dense index, evaluation, and half-data ladder runs.
- A100-40GB, 150 hours: UMBRELA grading plus the main stage-1 runs.
- **Remaining A100-80GB: ≈ 200 hours (≈ 250 with margin)**, covering the teacher, RLCD, stage 2 and leftover stage-1 runs.
  - About 130 if the teacher runs on 20k queries only.
  - About 60 with no LLM teacher and no decoder stage.

Kaggle limits to check: the weekly GPU quota (at ≈ 30 h/week, 200 hours spans about 7 weeks), 12-hour sessions, and about 20 GB of notebook output.

### A plan that fits 150 A100-40GB hours

Teacher on 10k queries; ladder items tested on half the data; 2 RLCD runs; Laya-only stage 2.

It drops the 4B decoder, full leave-one-out and the extra seeds, but still covers every proposal commitment.

### Decision APIs

Mitran will arrange the keys. Jev and Gemini Decision 1 score each BM25 pool with one yes/no question per passage. That is about **310M input tokens per API**, covering dev, DL, 5 BEIR sets, NevIR and the calibration split under 4 configurations, plus BRIGHT and FreshStack under 1.

| API | Estimated cost | Ask for |
|---|---|---|
| Gemini Decision 1 | ≈ $31 | **$50** |
| Jev | ≈ $13 | **$20**, plus early access |

Jev's 32k context forces one passage per call on BRIGHT and FreshStack.

### Rented-GPU prices (published trackers, Nov 2026; verify before paying)

| Provider | Price |
|---|---|
| Vast.ai A100 40GB | median ≈ $0.68/h (range $0.58–0.90) |
| Lambda A100 40GB | ≈ $1.99/h |
| A100 80GB | ≈ $1.07–1.60/h |

Weekly published rates are rare. SF Compute sells time blocks of any length; otherwise a week is simply 168 hourly-billed hours. Hourly billing is better for bursty work.

The Mac has 101 GB free: small downloads go there, and the large ones (teacher weights, MS MARCO v2) go on the cluster. Open, non-gated models are used, so no Hugging Face token is needed.

---

## 12. Proposal compliance

Checked against the proposal PDF. Every model and experiment commitment is covered.

| # | Proposal text | Gap | Fix |
|---|---|---|---|
| 1 | "Calibration will use **Brier score and reliability plots**" | The projections page charts ECE | Switch to Brier plus a reliability plot; keep ECE secondary |
| 2 | "MAP, MRR@10, NDCG@10/100 … Recall@100, latency, and GPU memory" | The projections page shows only MRR@10 and nDCG@10 | Add the rest |
| 3 | "Training will use the course-provided … subset, relevance judgments, and retrieved hard negatives" | The plan adds teacher distillation, UMBRELA grades and synthetic queries | Make the labels-only model the main result; report the rest as extensions |
| 4 | "An **additional self-attention module**" | Super adds packed stage 2 and [INT] tokens inside the encoder | Make the late block the proposal's model; report the other two as ablations or extensions |

Additions beyond the proposal, all to be reported as extensions:

- all five FreshStack domains, all of BRIGHT, NevIR, and 5–7 BEIR sets;
- the hybrid first stage;
- the `rank` API type;
- the Jev and Gemini baselines;
- the DecisionRank comparison;
- the seed ensemble;
- TREC DL 2021–2023.

---

## 13. Open items

| Item | Owner |
|---|---|
| HPC details: cluster, GPU type, account or partition, storage, how jobs are submitted | Mitran |
| Jev and Gemini Decision 1 API keys | Mitran (arranging) |
| Git workflow: `main` or a branch with pull requests | Mitran |
| Split with Sanchusri: retrieval and evaluation ownership | Mitran + Sanchusri |
| Final report deadline | Mitran |
| Fix the projections page (Brier, reliability plot, efficiency, Recall@100, MAP/nDCG@100, transfer) | Claude, on go-ahead |
| Add a "Proposal vs extensions" section to the Super page | Claude, on go-ahead |
| Build v2/Super components, training extended to all eligible queries, dense index, transfer loaders | Claude, can start now |

---

## 14. Fallback project: `baseline/`

**Project scope.** Plan A is LayaRanker. Plan B, used if Plan A fails at any stage, is the original course Project 16 done on its own in [`baseline/`](baseline/README.md): a handful of pretrained bi-encoders and cross-encoders compared on standard datasets, plus transfer from MS MARCO to other collections and a robustness analysis. Plan B's best score on every collection is the bar LayaRanker must beat (section 10 of `baseline/RESULTS.md`).

**Encoders (9):**

- Bi-encoders: msmarco-MiniLM-L6-cos-v5 (MS MARCO only), BGE-small, BGE-base, E5-base-v2 (broad).
- Cross-encoders: TinyBERT-L2, MiniLM-L6, MiniLM-L12 (MS MARCO only), bge-reranker-base, gte-reranker-modernbert-base (broad).
- All load from safetensors. Contriever was dropped because it ships only pickle weights.

**Datasets collected (measured).** 2.2 GB in `data/external/`, revisions pinned in `MANIFEST.json`:

| Dataset | Contents |
|---|---|
| BEIR SciFact | 5,183 documents, 300 test queries |
| BEIR NFCorpus | 3,633 documents, 323 test queries |
| BEIR TREC-COVID | 171,332 documents, 50 test queries |
| BEIR Touché-2020 | 382,545 documents, 49 test queries |
| BEIR DBPedia-entity | 4,635,922 documents, 400 test queries |
| BRIGHT | 12 tasks, 1,384 queries; CC BY 4.0; includes its 2026-11 label corrections |
| FreshStack | 5 domains (angular 129, godot 99, langchain 203, laravel 184, yolo 57 = 672 queries; ≈272k chunks); CC BY-SA 4.0 |
| NevIR | 1,383 test / 948 train / 225 validation pairs; MIT |

- The BEIR university mirror did not respond, so all five sets came from Hugging Face's parquet copies.
- FreshStack's own loader runs code from the downloaded repository (`trust_remote_code=True`), so we parse its parquet ourselves and use only its evaluator.
- ClueWeb09 is licensed and not freely available, so it is excluded.

**Checks (measured):**

- Our nDCG@10 and Recall@100 match `pytrec_eval` exactly (31 tests passing).
- BM25 on SciFact gives nDCG@10 0.6605, against ≈ 0.665 in the BEIR paper.
- Smoke-run reranking on SciFact: BGE-small 0.708, TinyBERT 0.667.
- On the M5 in fp16, batched across queries: TinyBERT ≈ 1,000 pairs/s, BGE-small ≈ 730 pairs/s.

**What the course statement requires:** only comparing pretrained encoders. Training your own encoder and transfer testing are optional "could also" items. Under Mitran's instruction to "choose the best work to score high", Plan B also covers every optional item:

- **Our own encoders:** a ModernBERT-base bi-encoder and cross-encoder trained on identical data (the controlled bi-vs-cross comparison; the cross-encoder doubles as LayaRanker's control against plain ModernBERT), plus a Qwen3-0.6B LLM reranker trained with LoRA.
- **Document ranking:** BRIGHT long documents (8 tasks, 861 queries; biology median 2,758 words), FirstP vs MaxP.

**Lessons from the first runs (measured):**

- A training smoke test run alongside the main study ran out of GPU memory: the M5's 16 GB is shared between CPU and GPU. Training now runs only after part 1 finishes, with activation checkpointing and gradient accumulation.
- BRIGHT queries are whole forum posts, sometimes longer than 512 tokens alone. Cross-encoders therefore use longest-first truncation; truncating only the passage raises an error on those queries.

**Training moved to Kaggle (24 Nov 2026, Mitran's instruction):**

- The Mac does no training.
- Kaggle account `mitranramesh2te`. Private dataset `wsfinal-train-bundle` (411 MB: collection, training split, validation set), notebook `wsfinal-train-encoders` on T4 x2.
- The notebook embeds the exact local source files, smoke-tests every recipe, then trains:
  - GPU 0: the ModernBERT cross-encoder, then Qwen3-0.6B;
  - GPU 1: the ModernBERT bi-encoder.
- T4s use fp16 with loss scaling, since they have no fast bf16.
- A local test of the notebook's worker code caught a bug before upload: the output folder was passed as text where `train()` needed a path.
- Comparison 05's evaluation notebook reads the trained models directly from the training notebook's output.

**24 Nov 2026 events:**

- **Kaggle training v1 failed in its smoke test (by design, before any real training).**
  - The ModernBERT cross-encoder smoke passed.
  - The Qwen3 reranker crashed: recent `transformers` loads Qwen3 in bf16, so the new score head's gradients were bf16, which fp16 loss scaling can't unscale.
  - Fixes: every model trains from fp32 master weights. Qwen runs in fp32 on GPUs without bf16 (T4), because Qwen-family activations can overflow fp16. At evaluation, Qwen uses bf16 where available.
  - Both untested paths (Qwen and bi-encoder) were then smoke-run on the Mac's CPU with real weights, including saving, reloading and scoring through the evaluation path. v2 was pushed.
- **The baseline study was killed when the agent session ended** (log stopped at 00:34, during E5). It was restarted with `baseline/launch_detached.py` as its own process group, so it survives session ends (log `work/baseline/study.log`). It resumed from disk.
- **The GitHub invitation for Sanshiv123** (write access to `mitran27/WS-project`) was cancelled and re-sent at Mitran's request. The API had not marked the old one as expired.

**Rule (24 Nov 2026, Mitran): never touch the Mac GPU.**

- The running baseline study was stopped. Results already computed on the Mac GPU before the instruction are kept and not recomputed.
- `pick_device()` now returns CUDA or CPU only and refuses MPS.
- All GPU work, scoring included, runs on Kaggle.

**Per-comparison folders (24 Nov 2026, Mitran):** the study is split into six folders under `baseline/comparisons/`, each with a README, a `run.sh` and its own `RESULTS.md`:

| Folder | Comparison |
|---|---|
| 01 | Published bi vs cross on MS MARCO |
| 02 | Transfer and robustness |
| 03 | First stage, dense vs BM25 |
| 04 | Documents, FirstP vs MaxP |
| 05 | Our trained bi vs cross, plus Qwen3 |
| 06 | Efficiency |

Each `run.sh` works like this:

- `baseline.kaggle_eval push` builds the BM25 pools on CPU, uploads the data bundles (private datasets `wsfinal-eval-<family>`), and pushes the notebook `wsfinal-eval-NN`, which scores only the missing (collection, model) runs on T4 x2.
- `fetch --wait` copies the results back, scores them on CPU and rebuilds the tables.

The worker was tested locally on CPU with small fake bundles (reranking and dense retrieval).

---

## 15. Final architecture and Kaggle jobs (24 Nov 2026)

**Final design** (page: LayaRanker Final Architecture):

- **Core:** the vector-level stage 1, which is the proposal's design.
  - Laya + LoRA pair encoder → projection → candidate attention with [SET], no positions → shared ordinal head + set head → base-rate calibration → expected-F1 decision layer.
- **Gated by validation:** [INT] in-layer tokens, the BM25 feature, 2 blocks, 512 tokens, distillation, full fine-tuning, the seed ensemble, packed stage 2 (Laya or 4B decoder), and the hybrid first stage (full system only).
- **Core controls:** the pointwise variant, the equal-size control, and plain ModernBERT-large.

**Compute (estimates):**

| Scope | A100-40GB hours |
|---|---|
| Core | ≈ 130 |
| Recommended | ≈ 300 |
| Full | ≈ 470 |

- Wall-clock for Full: ≈ 4.5–5 days on 4 GPUs; ≈ 1.5–2 days on 16+, where the sequential chain (≈ 36 h) is the limit.
- Kaggle covers ≈ 170 T4 hours of lighter work: cross-encoder teacher scores, the frozen pilot, and evaluation.

**Kaggle status:**

- Baseline comparison **01 completed**: 9 runs fetched, scored and tabled.
- Comparison **03 was running**. 02, 06 and 04 are pushed as slots free up.
- Kaggle allows 2 batch GPU sessions per account, and the CLI exits 0 even when it refuses a push ("Maximum batch GPU session count of 2 reached"). `kaggle_eval.push` now checks for "successfully pushed", and `fetch --wait` fails fast on a notebook that does not exist.
- **Frozen-feature pilot** (stage A, `src/rerank/kaggle_features.py`, notebook `wsfinal-laya-features`):
  - Kaggle encodes the training groups plus the val/calib/dev/DL19/DL20 pools with Laya in fp16.
  - The heads (pointwise, candidate, ffn_control) then train on the Mac CPU and are scored on dev, DL19 and DL20 (`work/results/pilot.*.json`).
  - Tested locally on CPU before pushing: the config renders, Laya loads, and 2 DL19 queries encode correctly.

---

## 16. Deadline and build progress (24 Nov 2026)

**Deadline: 20 Dec 2026.** Mitran will provide the cluster resources.

| Dates | Work |
|---|---|
| 24–30 Nov | Baselines + graded / [SET] / decision-layer build |
| 1–7 Dec | [INT] tokens, distillation, improvement ladder, stage 2 |
| 8–13 Dec | RLCD, ablations, transfer |
| 13 Dec | Experiments freeze |
| 14–19 Dec | Report and slides |
| 20 Dec | Buffer |

With ample GPUs, engineering and writing time are the binding constraints, not compute.

**Built today, all off by default so existing runs and checkpoints are unchanged:**

- **Graded head** (`ModelConfig.ordinal`): ordered thresholds θ₁ < θ₂ < θ₃ on one score, with P(g ≥ k) = σ(s − θₖ).
  - Binary labels supervise P(g ≥ 2), the TREC "relevant" grade.
  - Ranking by s, by P(relevant) or by expected grade gives the same order.
- **[SET] token + set head** (`ModelConfig.set_token`, candidate variant only): P(any passage relevant).
  - Training builds empty pools by hiding the judged positives in 15% of groups. These labels stay noisy until teacher scores can filter false negatives (N1).
- **Decision layer** (`src/rerank/decision.py`): the result count k is the one maximising exact expected F1 (Poisson-binomial dynamic programming).
  - Returning nothing scores P(no relevant passage), taken from the set head or the product rule, so abstention falls out of the same objective.
  - Evaluation helpers: set precision/recall/F1, risk–coverage, count error.
- **Mac-GPU rule** enforced in `pick_device()`, which returns only CUDA or CPU and refuses MPS. Hiding MPS from torch was tried and reverted, because it breaks torch's compiler.
- Expected F1 was checked against brute-force enumeration before the tests were removed.
- **All test files were deleted (24 Nov 2026, at Mitran's request).** Changes are now checked with quick one-off runs instead.

---

## Sources

**Decision models**

- [TypeSafe: System One models and Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
- [Laya model card](https://huggingface.co/convaiinnovations/laya)
- [Gemini Decisions API](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/)
- [Cloudflare Clef](https://blog.cloudflare.com/clef-decision-models/)
- [awesome-system-one](https://github.com/andyrewlee/awesome-system-one)

**Rerankers**

- [DecisionRank](https://arxiv.org/abs/2610.42128)
- [System One Models Are Not Better Rerankers](https://arxiv.org/abs/2610.32318)
- [Set-Encoder](https://arxiv.org/abs/2404.06912)
- [EBCAR](https://arxiv.org/abs/2510.13329)
- [FIRST](https://arxiv.org/abs/2406.15657)
- [Permutation self-consistency](https://arxiv.org/abs/2310.07712)
- [ReasonEmbed](https://arxiv.org/abs/2510.08252)
- [SetRank](https://arxiv.org/abs/1912.05891)

**Labels and calibration**

- [Shallow pooling for sparse labels](https://arxiv.org/abs/2109.00062)
- [RocketQA](https://arxiv.org/abs/2010.08191)
- [UMBRELA](https://arxiv.org/abs/2406.06519)
- [Regression-compatible ranking](https://arxiv.org/abs/2211.01494)
- [Learning to Rank when Grades Matter](https://arxiv.org/abs/2306.08650)

**Thresholds and truncation**

- [Thresholding classifiers to maximize F1](https://arxiv.org/abs/1402.1892)
- [Optimizing F-measures](https://arxiv.org/abs/1206.4625)
- [Choppy](https://arxiv.org/abs/2004.13012)
- [AttnCut](https://arxiv.org/abs/2102.12793)
- [Ranked list truncation for LLM re-ranking](https://arxiv.org/abs/2404.18185)
- [Conformal ranked retrieval](https://arxiv.org/abs/2404.17769)

**Benchmarks**

- [FreshStack](https://arxiv.org/abs/2504.13128)
- [BRIGHT](https://arxiv.org/abs/2407.12883)
- [NevIR](https://arxiv.org/abs/2305.07614)
- [BEIR](https://arxiv.org/abs/2104.08663)

**GPU pricing**

- [Flopper A100 pricing](https://flopper.io/pricing/nvidia-a100)
- [Thunder Compute A100 pricing](https://www.thundercompute.com/blog/nvidia-a100-pricing)
- [SF Compute](https://sfcompute.com)

## 17. LayaRanker full A100 plan in 7 phases (24 Nov 2026)

The final architecture is now called **LayaRanker**. This is the full design (≈ 450 A100-40GB hours plus ≈ 100 h margin, so ask for 550), split into phases with go/no-go checks. Every improvement is kept only if validation improves (nothing-optional rule). Hours are estimates until the Phase 1 smoke job measures real seconds per step.

| # | Phase | Dates | A100-40GB h | Depends on |
|---|---|---|---|---|
| 1 | Basics: smoke, core and controls, seeds, cost measurement | Nov 25–28 | 20 | cluster access |
| 2 | Labels and teachers: UMBRELA + synthetic queries, cross-encoder teacher scores, 27B LLM teacher over all ≈ 58k pools | Nov 27–Dec 2 | 127 | — |
| 3 | Stage 1 improvements, full data: [INT] tokens, graded ordinal, distillation, 2 blocks, 512 tokens, BM25 feature, full fine-tune vs LoRA, harder negatives, hybrid pools | Nov 30–Dec 5 | 110 | 2 (distillation, graded) |
| 4 | Final stage 1: winning combination, 5 seeds, seed ensemble, leave-one-out ablations | Dec 4–7 | 75 | 3 |
| 5 | Stage 2 packed top-20: Laya and a 4B decoder | Dec 5–9 | 48 | 4 |
| 6 | RLCD, including full-cascade RL | Dec 8–11 | 45 | 4 (+5) |
| 7 | Evaluation and freeze: all benchmarks, latency and memory, calibration of the final systems | Dec 10–13 | 22 | 4–6 |
| — | Report and slides; **final submission Dec 18**, Dec 19–20 buffer (Dec 20 is the hard deadline) | Dec 14–18 | — | — |
| | Total | | ≈ 447 (+ ≈ 100 margin) | |

Needs 4 A100s at once (at least 2 on one node for the teacher). Available so far: 150 A100-40GB hours (20 granted to start), so the full plan is short by ≈ 300 h (≈ 400 with margin).

---

## 18. Phase 1 results on the A100 (measured, 25 Nov 2026)

Nine runs on NYU Torch (A100-40GB), 3,000 steps × 8 queries, LoRA rank 16, 256 tokens, 20,000 training queries. Each ≈ 1.17 A100 h; Phase 1 used ≈ 10.6 of the 20 granted hours. Checkpoint = best validation MRR@10 (500 val queries); scored live on BM25 top-100 pools.

| Run | Val MRR@10 | Dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 |
|---|---|---|---|---|
| BM25 | — | 0.398 | 0.452 | 0.491 |
| Pointwise s13 / s14 / s15 | 0.539 / 0.536 / 0.541 | 0.606 / 0.609 / 0.602 | 0.734 / 0.732 / 0.729 | 0.707 / 0.710 / 0.705 |
| Core (candidate + [SET] + ordinal) s13 / s14 / s15 | 0.540 / 0.542 / 0.537 | 0.605 / 0.599 / 0.615 | 0.725 / 0.733 / 0.739 | 0.699 / 0.718 / 0.697 |
| Candidate only s13 | 0.545 | 0.610 | 0.734 | 0.715 |
| FFN control s13 | 0.538 | 0.604 | 0.736 | 0.711 |
| Plain ModernBERT-large core s13 | 0.549 | 0.601 | 0.735 | 0.726 |
| Best baseline (bar) | — | 0.636 bge-reranker-base | 0.746 minilm-l12-ce | 0.750 bge-reranker-base |

- **Seed means, core vs pointwise:** dev 0.606 vs 0.606, DL19 0.732 vs 0.732, DL20 0.705 vs 0.707. Candidate attention adds nothing at this training scale.
- **Laya vs plain ModernBERT-large:** no measurable advantage for Laya's decision pretraining (one seed each).
- **Within the projection** (dev 0.60–0.67, DL19 0.69–0.76) but at its low end; 0.02–0.04 below the bar.
- **Validation plateaus by step 1,500 while training loss keeps falling** (core s13: val 0.503 → 0.540 at 1.5k, flat after; loss 1.07 → 0.55). The limit is data/supervision, not steps: the runs see 20,000 of 60,201 eligible queries with one judged positive each; the published cross-encoders were trained on ≈ 500k queries.

### 17b. Full plan without the hidden cuts (estimate, 25 Nov 2026)

The 447 h plan still holds cuts: winners chosen on 500 val queries and 1 seed, no learning-rate search, ladder items tested one at a time, an optional 4-bit teacher, and training limited to the 1M subset (60k of 503k judged queries). Costs below use the measured 1.2–1.4 s per step (8 queries, 256 tokens, LoRA); full fine-tuning and 512 tokens are assumed to be about 3× slower (not yet measured).

| Scope | A100-40GB h | With 15% margin | GPUs to meet the 13 Dec freeze |
|---|---|---|---|
| §17 plan as written | 447 | ≈ 550 | 4 |
| A. Same data, no cuts: 3 seeds per ladder decision (+165), 1,000 val queries + bootstrap (+15), learning-rate search (+15), bf16 teacher (+20), 3-seed leave-one-out (+55), paired combinations (+30) | ≈ 750 | ≈ 860 | 5–6 |
| B. A + full MS MARCO training (503k queries, 8.8M passages): cross-encoder teacher on all (+17), final model ×3 seeds, pointwise control and 2 ablations at 503k (+420); LLM teacher stays on 58k | ≈ 1,190 | ≈ 1,370 | 8 |
| C. B + 27B LLM teacher on all 503k (+840) | ≈ 2,030 | ≈ 2,330 | 12–16 |

### 18b. Training on the full MS MARCO collection (25 Nov 2026)

Mitran decided to train on the full 8.8M-passage MS MARCO collection; validation, calibration and every reported number stay on the course 1M corpus.

- **Correction to §18.** Validation stops rising at step ≈ 1,500 = 12,000 queries, *inside the first pass* over the 15,761 trainable queries (the pass ends at step ≈ 1,970). The training loss on unseen queries flattens too (0.50 → 0.48 over steps 1,250–2,000) and only falls further in the second pass (0.38), which is memorisation. So repeated data is not what stops it; more queries may still help through diversity, but this is now an open question that stages 3 and 4 answer, not a diagnosis.
- **Pools (`rerank fullpool`, `src/rerank/data/fullpool.py`):** same BM25 (tokenizer, k1 1.2, b 0.75, top 100) over 8,841,823 passages, 1,471,950 terms, 356M postings; built in 5.4 min, 7.9 GB peak RAM on the Mac CPU. The course passages are byte-identical to the official collection (1,971/1,971 sampled).
- **Exact fast search:** postings hold precomputed impacts; a query scores only passages holding a rare term (df ≤ 200k) and proves no other passage can reach the top 100 (sum of the common terms' largest impacts < 100th score), else scans all. On 300 queries: identical scores to the full scan (rankings differ only in the order of tied, mostly duplicate, passages), 85 vs 113 ms per query. 4 workers: 64 ms per query overall (8 workers are slower: memory bandwidth), ≈ 9 h for all queries.
- **Queries (`train500`):** 502,939 judged → minus 16 held-out text overlaps, minus 2,000 val/calib → **500,923**. On a 2,000-query sample, 62.6% have their positive in the top 100 → ≈ 314k trainable (Phase 1: 15,761; stage 3: 46,074).
- **Pools built (25 Nov, 17:23):** all 500,923 queries retrieved in 6.4 h on 4 CPU workers; **308,826 (61.7%) have their positive in the top 100**; 3 queries have no indexed term. `work/candidates/train500.tsv` is 1.54 GB. A training job loads it plus the 6.82M passages it needs from the full collection in ≈ 2.5 min, 5.6 GB peak memory (job limit 48 GB). Pushed to wsfinal-hpc as 17 plain 90 MB parts (ids and BM25 scores only).
- **A100 stage 4:** core and pointwise at 8,000 steps (matched to stage 3's 58k runs) and one full pass (≈ 39,000 steps, ≈ 15 h). Total ≈ 22 A100 h on top of the 25 h budget.

---

## 19. The LayaRanker plan: full data, agile, 500–550 A100 h (25 Nov 2026; sprint table superseded by §20)

Mitran's budget: **500–550 A100-40GB hours**. Planned use ≈ 420 h, leaving ≈ 100 h (≈ 20%) of margin. This plan replaces the 7-phase schedule of §17.

### How it works

- **A complete LayaRanker exists at the end of every sprint.** Each sprint starts from the current best model, screens a few changes on top of it, promotes the winners, and evaluates the new best on dev, DL19 and DL20. The report section for each sprint is drafted as it closes. If time or GPUs run out, the latest release is the result.
- **All screens train on the full data (train500, ≈ 314k trainable queries)** for 8,000 steps (≈ 3.5 A100 h), against the current best at the same length. No more 20k runs.
- **Selection uses only the 1,000 validation queries**, never dev, DL19 or DL20 (the reported sets; 43 and 54 TREC queries are too noisy to choose by).
- **Promotion gate:** the mean MRR@10 gain is ≥ +0.005 over the current best, both seeds improve, and the paired bootstrap's 95% lower bound (pooled over seeds) is above 0. Exceptions: a change that costs nothing at inference is kept at ≥ 0 when it is also needed for a proposal claim (graded head, [SET]).
- **One change per screen.** Gains are checked together at the end by leave-one-out ablations.
- **Kill rule:** a direction is closed after 2 null screens, recorded here with its numbers so it is never rerun.
- **Four GPUs are always busy:** the next screens are queued before the current ones finish.

### Avoid

| Avoid | Why |
|---|---|
| Choosing anything by dev, DL19 or DL20 | They are the reported results; choosing by them inflates every number |
| Decisions from 1 seed on gains < 0.01 | The seed spread in Phase 1 was ≈ 0.005–0.016 on dev |
| Loss tweaks beyond the planned set, and post-processing as a lever | Past work: noise after the first 2–3 variants; gains came from data, labels and new signals |
| 512 tokens for passages | Measured: 0.04% of MS MARCO passages exceed 256 tokens (median 70) |
| 27B LLM teacher over all queries, UMBRELA grades, synthetic queries | 150+ h; the cross-encoder ensemble teacher covers all 314k queries for ≈ 10 h. An LLM teacher returns only if the bake-off shows it is clearly better |
| A quantized teacher | Compression of the teacher (Mitran: compress nothing) |
| 4B decoder stage 2, 4 shuffles, full-cascade RL | ≈ 10× inference cost; the literature finds packing hurts small models and RL on hard top-1 did not help |
| Full passes before the recipe is fixed | A full pass is 15–30 h; it is spent only on the final recipe |
| Building [INT] tokens or 2 blocks while candidate attention adds nothing | Engineering days for a direction with no signal; gated (Sprint 2) |
| Idle GPUs | The most expensive mistake |

### Sprints

| Sprint | Dates | Question | Runs | A100 h |
|---|---|---|---|---|
| **0. Scale** | Nov 25–28 | Does more data help? Does candidate attention help at scale? Laya vs ModernBERT-large at 58k? | Phase 1 (done), stage 3 (58k, running), stage 4 (500k: core, pointwise, 16k steps) | 46 (10.6 used) |
| **1. Labels and recipe** | Nov 28–Dec 2 | What does each training-signal change add? | Teacher bake-off on val (CE ensemble vs Qwen3-Reranker-4B vs 27B; ≈ 3 h). Cross-encoder ensemble teacher on all train500 pools (≈ 10 h). Screens, 2 seeds each: distillation (core *and* pointwise), inserted positives, dense hard negatives (bi-encoder index over 8.8M), BM25 feature; learning rate 1e-4 / 4e-4 at 1 seed. 4B teacher over all pools only if the bake-off favours it (≤ 25 h) | ≈ 85 |
| **2. Capacity and architecture** | Dec 2–5 | Is the model or the attention the limit? | Full fine-tuning vs LoRA; mixed group sizes 16–64. If candidate attention beats pointwise by the gate: 2 blocks, [INT] tokens. If not: one last test (candidate attention with distillation, where listwise teacher signals may give context a role), then the direction closes and the report says so | ≈ 50 |
| **3. Finals** | Dec 4–9 | The headline numbers | The final recipe, one full pass × 3 seeds; pointwise control × 2 seeds and plain ModernBERT-large × 1 at the same recipe (proposal D4); 4 leave-one-out ablations × 2 seeds at screen length; seed ensemble (inference only) | ≈ 180 |
| **4. Extensions** | Dec 8–11 | Do a second stage and RLCD add anything on top? | Packed Laya stage 2 over the top 20: one screen, a full run only if promoted. RLCD: one run, a second if it promotes. Hybrid first stage over the course corpus (eval only) | ≈ 35 |
| **5. Evaluation and freeze** | Dec 10–13 | Every reported number | Final, controls and ensemble on dev, DL19/20, BEIR, BRIGHT, FreshStack and NevIR; latency and memory; calibration, Brier and reliability plots (CPU) | ≈ 25 |
| | | | **Total** | **≈ 420 (+ ≈ 100 margin)** |

Releases: **R0** Nov 28 (core at 500k) · **R1** Dec 2 (+ labels/recipe) · **R2** Dec 5 (+ capacity) · **R3** Dec 9 (finals, 3 seeds) · **R4** Dec 11 (+ extensions if promoted) · freeze Dec 13 · report Dec 14–17 · submit Dec 18.

### Code work (Claude, on CPU, ahead of each sprint)

- **Before Sprint 1:**
  - validation on all 1,000 queries + the bootstrap gate;
  - inserted positives;
  - empty pools for the [SET] head *added* to the batch instead of replacing groups (today the core model gets 15% less ranking signal than pointwise);
  - teacher scoring job + distillation loss (listwise KL + MarginMSE);
  - dense negatives pipeline;
  - BM25 feature.
- **Before Sprint 2:** full fine-tuning, mixed group sizes; [INT] tokens only if the gate opens.
- **Before Sprint 4:** the packed stage 2 and RLCD on the final model.

---

## 20. Full LayaRanker in 500 A100 h (25 Nov 2026; the plan of record)

Mitran's budget: **520 A100-40GB h**, of which ≈ 20 are the initial grant (Phase 1, 10.6 h used, plus stage 3, ≈ 13.5 h, running). **≈ 500 h remain**; this plan uses ≈ 445 and keeps ≈ 55 (≈ 11%) as margin. It builds the whole architecture. Every component is tested once, at full data, and kept only if it passes the §19 gate; the rules and the avoid list of §19 still apply.

### The architecture being built

| Part | Status | Sprint |
|---|---|---|
| Laya backbone, LoRA or full fine-tuning | LoRA built; full fine-tuning to build | 2 |
| Projection → candidate attention + [SET] → ordinal and set heads | built | — |
| Calibration (base-rate matched) → expected-F1 decision layer, abstention | built (CPU) | 6 |
| Full-data training: train500, inserted positives, dense hard negatives | pools tonight; rest to build | 1–2 |
| Distillation: cross-encoder ensemble teacher, an 8B LLM teacher if it wins the bake-off | to build | 1–2 |
| [INT] tokens inside the encoder, 2 attention blocks, BM25 feature, mixed group sizes | to build (2 blocks is a config switch) | 3 |
| Packed Laya stage 2 over the top 20 | to build | 5 |
| RLCD | port the frozen-head RL objective to fine-tuning | 5 |
| Hybrid first stage (BM25 + dense), seed ensemble | to build (eval only) | 5–6 |

### Budget

Full fine-tuning is assumed to cost ≈ 2× LoRA per step (not yet measured): a full pass over the ≈ 314k trainable queries is ≈ 15 h with LoRA, ≈ 30 h with full fine-tuning. A screen is 8,000 steps.

| Sprint | Dates | Work | A100 h |
|---|---|---|---|
| 0. Scale | Nov 25–28 | Stage 4: core and pointwise at 500k (8,000 steps), core at 16,000 steps | 13.5 |
| 1. Labels | Nov 28–Dec 1 | Teacher bake-off on val (CE ensemble vs an 8B LLM reranker), 3 h. CE ensemble (bge-reranker-large, gte-reranker-modernbert, MiniLM-L12) over all train500 pools, 12 h. Dense negatives (bi-encoder over 8.8M), 3 h. 8B LLM teacher over all pools only if it wins the bake-off clearly, 25 h | 43 |
| 2. Recipe | Dec 1–3 | Screens × 2 seeds: the recipe bundle (distillation + dense negatives + inserted positives) vs R0; LoRA vs full fine-tuning; learning rate for full fine-tuning; CE vs LLM teacher (if run) | 31 |
| 3. Architecture | Dec 2–5 | Screens × 2 seeds on the R2 recipe: [INT] tokens, 2 blocks, BM25 feature, mixed group sizes 16–64 | 44 |
| 4. Finals | Dec 5–9 | One full pass each: LayaRanker × 3 seeds (90), labels-only × 2 (60, the proposal's main result), pointwise control × 2 (60). Plain ModernBERT-large × 2 at screen length (10). Leave-one-out for each kept part, screen length (25) | 245 |
| 5. Stage 2 and decisions | Dec 6–11 | Packed stage 2 developed on the R2 model while the finals train, then trained on the final model (screen 10, full run 20 if promoted). RLCD (8). Hybrid first stage (2) | 40 |
| 6. Evaluation | Dec 10–13 | Final, ensemble and controls on dev, DL19/20, BEIR, BRIGHT, FreshStack, NevIR; latency and memory; calibration (Brier, ECE, reliability), decision F1, risk–coverage | 25 |
| | | **Total (+ ≈ 55 margin)** | **≈ 445** |

If LoRA beats full fine-tuning, the finals cost about half and the margin grows to ≈ 175 h. If the margin is needed, it goes in this order: the LLM teacher, then stage 2's full run, then the third final seed.

Releases: **R0** Nov 28 · **R1** Dec 1 (labels) · **R2** Dec 3 (recipe) · **R3** Dec 5 (architecture) · **R4** Dec 9 (finals) · **R5** Dec 11 (stage 2, RLCD) · freeze Dec 13 · report Dec 14–17 · submit Dec 18.

### Code work (Claude, CPU), ahead of each sprint

- **Nov 26–28:**
  - validation on 1,000 queries + bootstrap gate;
  - inserted positives;
  - empty pools added, not substituted;
  - teacher scoring job;
  - distillation loss (listwise KL + MarginMSE);
  - dense negatives;
  - full fine-tuning.
- **Nov 29–Dec 2:** [INT] tokens, BM25 feature, mixed group sizes.
- **Dec 2–6:** packed stage 2, RLCD in fine-tuning, hybrid first stage, seed ensemble.

Wall-clock: ≈ 445 h over Nov 26–Dec 12 needs **3–4 A100s at once**; the finals alone are ≈ 245 h, ≈ 3 days on 4 GPUs.

---

## 21. Stage 3 results: 58k queries (measured, 26 Nov 2026)

8,000 steps × 8 queries on train58 (46,074 trainable queries from the course corpus, ≈ 1.4 passes), LoRA r16, 256 tokens. Each 8,000-step run took ≈ 2.6 A100 h (1.17 s/step with evaluation); stage 3 used 11.6 h, so **≈ 22.2 h of the 520 are spent (≈ 498 left)**. Checkpoint = best val MRR@10 (500 val queries).

| Run | Val MRR@10 | Dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 |
|---|---|---|---|---|
| Core, 20k queries (Phase 1, mean of 3 seeds) | 0.540 | 0.606 | 0.732 | 0.705 |
| Pointwise, 20k queries (Phase 1, mean of 3 seeds) | 0.539 | 0.606 | 0.732 | 0.707 |
| **Core 58k s13 / s14** | **0.557 / 0.551** | **0.624 / 0.617** | **0.734 / 0.740** | **0.725 / 0.712** |
| Pointwise 58k s13 | 0.545 | 0.609 | 0.716 | 0.694 |
| Core, plain ModernBERT-large, 58k s13 | 0.564 | 0.619 | 0.735 | 0.727 |
| Core, LoRA r64, 20k s13 | 0.527 | 0.610 | 0.715 | 0.719 |
| Best baseline (bar) | — | 0.636 | 0.746 | 0.750 |

- **Candidate attention now helps.** At 58k, core beats pointwise on val by +0.012 / +0.006 (both seeds). Paired bootstrap on dev vs pointwise-58k: s13 95% CI [+0.004, +0.025] MRR@10, s14 [−0.001, +0.018]. DL20 nDCG@10 s13 [+0.010, +0.052]. At 20k they were equal.
- **More data helps the candidate model, not the pointwise one.** From 20k to 58k queries: core dev +0.014 (0.606 → 0.620 mean), pointwise dev +0.003. The listwise model has more to learn from more lists.
- **Curves:** core's val MRR is still rising at step 8,000 (s13: 0.531 → 0.552 at 3k → 0.557 at 8k; s14: 0.515 → 0.551, best at the last step). Pointwise peaks at step 3,000 (0.545) and drifts down. So the 16k-step and full-pass runs of Sprint 0 are where the gain should show.
- **Laya vs plain ModernBERT-large:** still no Laya advantage (val 0.564 vs 0.557, dev 0.619 vs 0.624, DL within 0.002; 1 seed each). Laya stays the backbone (the proposal); the ModernBERT-large control in the finals settles it.
- **LoRA rank 64 is worse** (val 0.527 vs 0.540 at the same 20k setting; lower from the first evaluation, consistent with too large an effective step at alpha 128). Closed; capacity is tested by full fine-tuning in Sprint 2 instead.
- **Gap to the bar** narrowed from ≈ 0.030 to ≈ 0.012–0.019 on dev; DL19 is within 0.006–0.012.
- **Full pass cost, re-estimated:** 308,826 / 8 ≈ 38,600 steps × 1.17 s ≈ **12.5 h with LoRA** (was 15 h).

---

## 22. External audit (26 Nov) and the merged plan (supersedes §20's sprint table)

Mitran shared an audit and revised plan written by another agent ("LayaRanker Product Description, Audit & Revised Architecture Plan", 26 Nov). Each point was checked against the code and the numbers.

| # | Audit point | Verdict | Action |
|---|---|---|---|
| 1 | Inserted positives raise a full pass from 308,826 to 500,920 queries (38.6k → 62.6k steps) | **Correct.** §20's finals assumed 308k | Finals capped at 40,000 steps with full fine-tuning; 62.6k steps only if LoRA wins Sprint 2 (≈ 20.5 h per run) |
| 2 | Teacher over all 100 passages × 308–500k queries (30.9–50.1M pairs) is impossible in 12 h | **Overstated for the CE ensemble, correct for the 8B LLM.** Estimated A100 bf16 throughput at ≈ 120 tokens: bge-reranker-large ≈ 1.2k pairs/s, gte-reranker-modernbert ≈ 4k, MiniLM-L12 ≈ 15k → ≈ 10–11 h for 30.9M pairs. An unquantized 8B model manages ≈ 100–300 pairs/s, i.e. days | Measure throughput first (15-min job). Score all 100 for the 308k queries if it fits ≈ 12 h; otherwise a 32-passage subset. Inserted-positive queries: positive + 31 negatives. **8B LLM teacher dropped** |
| 3 | Packed stage 2 conflicts with ModernBERT's local attention (128-token window on 2 of every 3 layers): most passages can't see the query in those layers | **Correct** | Packed stage 2 cut from the plan (−30 h). One margin-funded screen (10 h) of a fixed version, with the query repeated before each passage, only if the buffer is intact after R4 |
| 4 | BM25 feature leaks inserted positives: a positive outside the top 100 always has the lowest BM25 score | **Correct** | Exact BM25 for inserted positives, and dense negatives (also outside the top 100) mixed into those groups. The BM25-feature screen must use them |
| 5 | Empty pools carry false negatives (unjudged relevant passages) | **Correct** | Empty pools added, not substituted; after Sprint 1, a pool counts as empty only if its max teacher score is below a threshold |
| 6 | Binary labels identify one ordinal threshold; a "TREC base rate" fitted on DL19/20 leaks | **Correct on thresholds** (code: only θ for grade 2 trains; the other two sit at fixed ±1 offsets with no gradient). **The leak is in the design text only**: Platt is fitted on `calib` labels, nothing reads DL19/20 | Anchor θ₁, θ₃ by teacher-score quantiles, checked against DL21's grade shares (external, not a reported set). Never DL19/20 |
| 7 | Pooling 2 seeds × 1,000 queries in a naive bootstrap understates the SE | **Correct** as a requirement (the 2-seed gate isn't built yet) | Gate resamples qids and averages the seeds per qid inside each draw |
| 8 | Budget double-counting (LLM teacher, stage 2, 3rd seed counted and listed as margin) and Sprint 4/5 overlap | **Misread:** §20 listed them as the *cut* order, not as extra margin use; the overlap was intended (stage 2 developed during the finals). Wording was ambiguous. Checkpoint/resume point is valid | Moot after the cuts. Checkpoint/resume built before Sprint 2 |
| 9 | OOD checked only at Sprint 6; docs lag | **Correct** | 15-min zero-shot probes (SciFact, FiQA, ArguAna, NevIR) after R0, R2, R3, R4 — diagnostic only, never for selection. Docs synced |

Also adopted: hybrid first stage as the explicit bridge from `baseline/` (best Part-1 bi-encoder + BM25 fusion; LayaRanker evaluated over BM25-100 and hybrid-100 pools); a **calibration/decision gate** for RLCD (Brier or decision F1 improves, qid-clustered CI > 0, MRR@10 not worse); a full-pass plain ModernBERT-large control; the four report artifacts (robustness frontier, quality–latency–memory Pareto, calibration under shift, data-scale crossover 20k → 58k → 500k).
Not taken as fact: "< 0.3 ms per query" for candidate attention — plausible (N = 100, d = 256) but to be measured in Sprint 6.

### Merged sprint table (plan of record)

| Sprint | Dates | Work | A100 h | Release |
|---|---|---|---|---|
| 0 · Scale | Nov 26–28 | Core and pointwise at 500k (8k steps), core at 16k steps; OOD probe #1; CPU Brier/reliability check of stage 3 (Laya vs ModernBERT-large) | 13.5 | R0 Nov 28 |
| 1 · Labels | Nov 28–Dec 1 | Teacher throughput test, then CE ensemble (bge-reranker-large + gte-reranker-modernbert + MiniLM-L12) over the training pools (≈ 12); dense negatives with Part 1's best bi-encoder over 8.8M (3) | 15 | R1 Dec 1 |
| 2 · Recipe | Dec 1–3 | × 2 seeds: distillation + dense negatives + leakage-safe inserted positives vs R0; LoRA vs full fine-tuning (measure the real step cost); full-FT learning rate; OOD probe #2 | 31 | R2 Dec 3 |
| 3 · Architecture | Dec 3–5 | × 2 seeds on R2: [INT] tokens, 2 blocks, BM25 feature (leak-safe), mixed group sizes 16–64; OOD probe #3 | 44 | R3 Dec 5 |
| 4 · Finals | Dec 5–9 | 40k steps with full FT (62.6k if LoRA wins): LayaRanker × 3 (90), labels-only × 2 (60), pointwise × 2 (60), plain ModernBERT-large × 1 (30), leave-one-out per kept part (25); OOD probe #4 | 265 | R4 Dec 9 |
| 5 · Bridge + RLCD | Dec 8–11 | Hybrid first stage (3), RLCD fine-tuning under the calibration gate (8), seed ensemble | 11 | R5 Dec 11 |
| 6 · Evaluation | Dec 10–13 | Dev, DL19/20, BEIR, BRIGHT, FreshStack, NevIR; latency and peak memory; Brier, ECE, reliability, decision F1, risk–coverage | 25 | freeze Dec 13 |
| | | **Total** (+ ≈ 93.5 h buffer of the ≈ 498 left) | **404.5** | |

Buffer use, in order: reruns and preemptions first; then the fixed packed-stage-2 screen (10 h) if still intact after R4. Cut order if short: third final seed (−30 h), then the second leave-one-out seed (−12 h).

### CPU code, Nov 26–28 (before Sprint 1)

1. 1,000-query, qid-clustered 2-seed bootstrap gate; CPU Brier/reliability check of stage 3.
2. Exact-BM25 inserted positives.
3. Additive empty pools (teacher filter once scores exist).
4. Teacher throughput test + subset-capable CE-ensemble scoring job.
5. Listwise KL + MarginMSE distillation loss.
6. Dense negative miner over 8.8M with the best Part-1 bi-encoder.
7. Full fine-tuning toggle.
8. Checkpoint/resume (unconditional).

Then Nov 29–Dec 2: [INT] tokens, normalized BM25 feature, mixed group sizes, ordinal-threshold anchoring. Dec 2–6: hybrid merger, RLCD in fine-tuning, seed ensembling, OOD probe job.

## 23. Sprint 0 results: scale to 500k queries (measured, 29 Nov 2026)

Single seed (s13), 8.8M-passage training collection, the 308,826 train500 queries with a retrieved positive (inserted positives not used yet). Val = the 500 queries scored during training.

| Run | Steps | val MRR@10 | dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 | A100 h |
|---|---|---|---|---|---|---|
| lr-pointwise-500k-s13 | 8k | 0.5549 | 0.6251 | 0.7444 | 0.7208 | 2.68 |
| lr-core-500k-s13 | 8k | 0.5442 | 0.6263 | 0.7329 | 0.7185 | ≈ 2.6 (killed after training) + 0.23 eval-only |
| lr-core-500k-16k-s13 | 16k | 0.5633 | 0.6198 | 0.7271 | 0.7201 | 5.08 |
| *lr-core-58k-s13 (stage 3)* | 8k | 0.5567 | 0.6236 | 0.7340 | 0.7253 | |
| *lr-pointwise-58k-s13 (stage 3)* | 8k | 0.5445 | 0.6087 | 0.7164 | 0.6940 | |

- **Scale helps pointwise (+0.010 val) but not core at 8k steps (−0.013).** Core needs the longer schedule: 16k steps is the best val (0.563), still within about one val SE of pointwise-500k. One seed on 500 queries can't separate them; the gate needs per-qid val runs (eval-only jobs 46637/46638 add `val`).
- **Calibration (CPU, `work/results/sprint0_calibration.json`).** Platt fitted on `calib`, applied elsewhere:
  - in distribution (dev) it works: Brier 0.0057 (core-58k) vs 0.0061 (ModernBERT-large backbone); ECE ≈ 0.002 for every run. **Laya and ModernBERT-large calibrate the same**; no backbone advantage;
  - on TREC DL it fails: calibrated Brier is *worse* than raw (DL19 0.296 vs 0.247; ECE 0.30). Cause: sparse labels. 0.9 % of MS MARCO pairs are marked relevant vs 34 % (DL19) and 19 % (DL20) of TREC's judged pairs; on DL19, 29 % of passages given p < 0.1 are relevant. This is audit item 5 (unjudged relevant passages count as negatives) showing up in the probabilities. Sprint 1's teacher labels are the fix; fitting a base rate on DL19/20 would leak (audit item 6) and stays forbidden.
- **Gate on the full 1,000 val queries (per-qid runs from eval-only jobs 46636–46638, 0.40 A100 h).** Base = pointwise-500k (val MRR@10 0.5706):
  - core-500k-16k 0.5773: +0.0068, 95 % CI [−0.003, +0.016], not promoted;
  - core-500k (8k) 0.5636: −0.0070, CI [−0.016, +0.001], not promoted.
  Candidate attention's stage-3 advantage (58k queries) is not significant at 500k with one seed. Sprint 2 settles it with 2 seeds.
- **Against the Phase 0 baselines** (`work/results/lr_vs_baselines.md`): no LayaRanker run beats the best published reranker yet. Dev: best is core-500k 0.6263 vs bge-reranker-base 0.6355 (−0.009, CI [−0.022, +0.005]). DL19: pointwise-500k 0.7444 vs MiniLM-L12-CE 0.7458 (−0.001, within noise). DL20: every run is significantly behind bge-reranker-base 0.7503 (−0.025 to −0.032). This is the bar Phase 2 has to clear.

## 24. Phase 2, sprint 2a (recipe): measured 1 Dec 2026

Labels only, course 1M subset, train58, 8k steps, 2 seeds per arm; gate on the full 1,000 val queries against lr-core-58k s13/s14 (val MRR@10 0.5643 / 0.5651, Brier 0.0109).

| Arm | Seeds (val MRR@10) | Δ | 95 % CI | Brier | Promoted |
|---|---|---|---|---|---|
| Dense hard negatives (bge-base top 100, ranks 6–100, half of each group) | 0.5660 / 0.5666 | +0.0016 | [−0.006, +0.009] | 0.0107 | no (gain < 0.005) |
| Full fine-tuning, lr 2e-5 | 0.5690 / 0.5667 | +0.0032 | [−0.005, +0.011] | **0.0119** | no (gain, Brier worse) |
| Full fine-tuning, lr 1e-5 | 0.5611 / 0.5604 | −0.0039 | [−0.011, +0.003] | 0.0099 | no |

- **R1 = R0 recipe** (LoRA, BM25 negatives); no composition check needed. Dev / DL19 / DL20 agree: no arm moves beyond noise.
- Full fine-tuning costs the same as LoRA on an A100 (2.65 h vs 2.6 h per 8k steps): the +23 h contingency is not needed.
- Dense mining: bge-base finds a judged positive in its top 100 for 56,885 of 58,201 training queries (BM25: 46,074).
- **The recipe is saturated; the remaining levers are the backbone and the architecture** (sprint 2b).
- **New selection split `seldev`** (1 Dec): 1,000 MS MARCO dev queries outside the course's 1,000 reported dev queries, with no normalized-text match to any training or reported query (477 removed); BM25 top-100 recall 0.833. `val`/`calib` are MS MARCO *training* queries, which a backbone pretrained on MS MARCO train (Ettin) may have seen; from sprint 2b on, selection uses `seldev` (val is still reported).
- Course data rebuilt locally on 1 Dec (the WS3 folder was deleted): `collection_subset.tsv` re-extracted from the official collection and checked against the course checksum (match), judgments from `experiments/A100/ids`, queries from the official release.
