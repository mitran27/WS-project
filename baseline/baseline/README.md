# Baseline study: bi-encoders vs cross-encoders

This folder is the **fallback project**: course Project 16 done on its own. It compares a handful of pretrained transformer bi-encoders and cross-encoders on standard datasets, then measures how well models trained on MS MARCO transfer to other collections.

It plays two roles:

1. **Plan B.** If the main project (then called LayaRanker, now DecisionRanker: a decision model with candidate attention and calibrated probabilities) fails at any stage, this study is a complete Project 16 deliverable by itself.
2. **The bar to beat.** Its best score on every collection is the floor that LayaRanker must stay above. [`RESULTS.md`](RESULTS.md) lists those floors.

The course description reads: *"compare the retrieval quality of different transformer-based cross-encoders and bi-encoders on standard datasets… identify a handful of encoders in the literature, download the software for them, and execute them on your data… evaluate to what degree encoders trained on one dataset, say MS MARCO, perform on another dataset, say BEIR… and see which methods are more robust."* Each part maps to a comparison folder:

| Course text | Status | Where it is answered |
|---|---|---|
| A handful of bi-encoders and cross-encoders from the literature, downloaded and run | required | 4 bi-encoders + 5 cross-encoders, listed below; [`01`](comparisons/01-pretrained-bi-vs-cross/) |
| "Passage or document datasets" | required (either kind) | Passages: MS MARCO dev, TREC DL 2019/2020 ([`01`](comparisons/01-pretrained-bi-vs-cross/)). Documents: BRIGHT long documents, FirstP vs MaxP ([`04`](comparisons/04-document-ranking/)) |
| "Training your own encoder, say based on a recent LLM architecture" | optional | ModernBERT-base bi- and cross-encoder trained on identical data, plus a Qwen3-0.6B LLM reranker ([`05`](comparisons/05-trained-bi-vs-cross/)) |
| Trained on MS MARCO, tested elsewhere (BEIR, ClueWeb09a) | optional | BEIR, BRIGHT, FreshStack, NevIR ([`02`](comparisons/02-transfer-robustness/)). ClueWeb09 requires a paid licence. |
| Which methods are more robust | optional | Gain over BM25, in-domain vs out-of-domain ([`02`](comparisons/02-transfer-robustness/)) |
| Cost of each approach | added | Latency and GPU memory ([`06`](comparisons/06-efficiency/)); dense first stage ([`03`](comparisons/03-first-stage-retrieval/)) |
| Training data vs architecture | added | Five published models fine-tuned on exactly our training data, as released vs fine-tuned ([`07`](comparisons/07-finetuned-existing/)) |

The two ModernBERT models we train form the most controlled bi- vs cross-encoder comparison in the study: same backbone, same training data and same hard negatives, so only the architecture differs ([`05`](comparisons/05-trained-bi-vs-cross/)).

## Design

- **Same candidates for everyone.** BM25 (k1 1.2, b 0.75) retrieves the top 100 per query, and every encoder reranks exactly those passages. On TREC DL's full collections the candidates are instead the official lists (top 1,000 passages, top 100 documents). Either way, every encoder sees the same candidates, so quality differences come from the encoder alone.
  - For MS MARCO the pools are the main project's pools from the 1M-passage course corpus.
  - For BRIGHT, its excluded ids are removed from the pools.
- **Bi-encoders are also tested as first-stage retrievers.** They retrieve over the whole corpus, and their Recall@100 is compared with BM25's ([`03`](comparisons/03-first-stage-retrieval/)). This separates retrieval coverage from reranking quality.
- **Robustness by design.** Each family includes models trained **only on MS MARCO** and models trained on **broad multi-source data**, so [`02`](comparisons/02-transfer-robustness/) can compare how the two kinds transfer.

### Encoders

| Key | Model | Type | Parameters | Training data (per model card) |
|---|---|---|---|---|
| `msmarco-minilm-bi` | sentence-transformers/msmarco-MiniLM-L6-cos-v5 | bi | 23M | MS MARCO only |
| `bge-small` | BAAI/bge-small-en-v1.5 | bi | 33M | broad |
| `bge-base` | BAAI/bge-base-en-v1.5 | bi | 109M | broad |
| `e5-base` | intfloat/e5-base-v2 | bi | 109M | broad |
| `tinybert-ce` | cross-encoder/ms-marco-TinyBERT-L2-v2 | cross | 4M | MS MARCO only |
| `minilm-l6-ce` | cross-encoder/ms-marco-MiniLM-L6-v2 | cross | 23M | MS MARCO only |
| `minilm-l12-ce` | cross-encoder/ms-marco-MiniLM-L12-v2 | cross | 33M | MS MARCO only |
| `bge-reranker-base` | BAAI/bge-reranker-base | cross | 278M | broad |
| `gte-reranker-modernbert` | Alibaba-NLP/gte-reranker-modernbert-base | cross | 149M | broad |
| `ours-modernbert-bi` | ModernBERT-base, trained by us (`baseline/train.py`) | bi | 149M | our MS MARCO training split |
| `ours-modernbert-ce` | ModernBERT-base, trained by us | cross | 149M | our MS MARCO training split |
| `ours-qwen3-ce` | Qwen3-0.6B decoder LLM + LoRA, trained by us | cross | 596M | our MS MARCO training split |

**How we train our encoders.** All three use 15,761 MS MARCO training queries from the 1M course subset, each with its judged positive and BM25 hard negatives. Validation and test queries never enter training. The step with the best validation MRR@10 is kept.

| Model | Training |
|---|---|
| ModernBERT cross-encoder | Full fine-tuning; listwise softmax loss over 1 positive + 15 negatives |
| ModernBERT bi-encoder | Mean pooling; InfoNCE with in-batch negatives plus 3 hard negatives, temperature 0.05 |
| Qwen3-0.6B reranker | Reads `Query: … Document: … Is the document relevant to the query?` and scores the last token; LoRA rank 16 on attention and MLP projections |

Each model uses its own conventions: [CLS] or mean pooling, cosine or dot product, and the BGE and E5 query/passage prefixes. Inputs are truncated to 512 tokens. All weights load from safetensors; Contriever was left out because it ships only pickle `.bin` weights.

**Checked against each model's official software.** On 50 TREC DL 2019 query–passage pairs (CPU, fp32), our scores match the `sentence-transformers` loader that each model card documents (`SentenceTransformer` for bi-encoders, `CrossEncoder` for cross-encoders): Spearman 1.000000 for all 9 models, largest absolute difference 2×10⁻⁴ (bge-reranker-base) and ≤ 4×10⁻⁶ for the rest. FlagEmbedding, BGE's own package, does not import under transformers 5, so BGE was checked through `sentence-transformers` too, which its model card also documents.

### Datasets

All files are downloaded at pinned revisions into `data/external/` (see `MANIFEST.json`). They are read as data only: parquet, TSV and JSON lines.

| Collection | Queries | Corpus | Headline metric | License |
|---|---|---|---|---|
| MS MARCO dev (course subset) | 1,000 | 1M passages | MRR@10 | MS MARCO: non-commercial research |
| TREC DL 2019 / 2020 | 43 / 54 | same 1M | nDCG@10 (grade ≥ 2 for MAP) | same |
| BEIR SciFact | 300 | 5,183 | nDCG@10 | per collection |
| BEIR NFCorpus | 323 | 3,633 | nDCG@10 | per collection |
| BEIR TREC-COVID | 50 | 171,332 | nDCG@10 | per collection |
| BEIR Touché-2020 | 49 | 382,545 | nDCG@10 | per collection |
| BEIR DBPedia-entity | 400 | 4,635,922 | nDCG@10 | per collection |
| BRIGHT (12 tasks) | 1,384 | 12 corpora | nDCG@10 | CC BY 4.0 |
| FreshStack (5 domains) | 672 | 5 corpora (≈272k chunks) | α-nDCG@10, Coverage@20, Recall@50 | CC BY-SA 4.0 |
| BRIGHT long documents (8 tasks) | 861 | whole web pages (e.g. biology median 2,758 words) | nDCG@10, FirstP and MaxP | CC BY 4.0 |
| NevIR test | 1,383 pairs | 2 documents per pair | pairwise accuracy | MIT |

ClueWeb09, mentioned in the course description, is licensed and not freely downloadable, so it is not included.

### Metrics

- **MS MARCO, BEIR and BRIGHT:** the shared trec_eval-compatible code in `decisionranker.eval.metrics`. It was verified against trec_eval in assignment 3 and against `pytrec_eval`.
- **FreshStack:** the official `freshstack` evaluator.
- **NevIR:** a pair counts as correct only if both of its queries rank their own document first, so random scoring gets 0.25.
- **Comparisons:** paired bootstrap intervals over queries for the key comparisons.

## Comparisons

Each comparison has its own folder under [`comparisons/`](comparisons/), holding:

- `README.md`: the question, what is compared, what is held fixed, data and metrics;
- `run.sh`: only that comparison's commands;
- `RESULTS.md`: only that comparison's tables.

| Folder | Question |
|---|---|
| [`01-pretrained-bi-vs-cross`](comparisons/01-pretrained-bi-vs-cross/) | Published bi- vs cross-encoders on MS MARCO and TREC DL |
| [`02-transfer-robustness`](comparisons/02-transfer-robustness/) | Do MS MARCO gains transfer (BEIR, BRIGHT, FreshStack, NevIR), and which methods are more robust? |
| [`03-first-stage-retrieval`](comparisons/03-first-stage-retrieval/) | Bi-encoders vs BM25 as first-stage retrievers (Recall@100) |
| [`04-document-ranking`](comparisons/04-document-ranking/) | Long documents: FirstP vs MaxP |
| [`05-trained-bi-vs-cross`](comparisons/05-trained-bi-vs-cross/) | Our ModernBERT bi- vs cross-encoder on identical data, plus a Qwen3 LLM reranker |
| [`06-efficiency`](comparisons/06-efficiency/) | Latency and GPU memory |
| [`07-finetuned-existing`](comparisons/07-finetuned-existing/) | Published models as released vs fine-tuned on our training split |

[`RESULTS.md`](RESULTS.md) indexes them and lists the bar LayaRanker must beat.

## Running it

**No work runs on the Mac GPU.** GPU scoring and training need a CUDA GPU; on the Mac, only BM25 pools, scoring of runs and tables run, on CPU. `pick_device()` refuses MPS.

```bash
uv pip install -e '.[baseline]'
sh baseline/baseline/comparisons/01-pretrained-bi-vs-cross/run.sh     # any comparison, on a CUDA machine
python main.py baseline comparison 02-transfer-robustness --plan   # what is still missing
python main.py baseline report                       # rebuild every RESULTS.md
```

`baseline comparison <name>` builds the BM25 pools, computes only the runs that are still missing (`baseline/baseline/plan.py` defines each comparison), scores them and rewrites `RESULTS.md`. Results that already exist are never recomputed. Comparisons 05 and 07 first need `baseline train <keys>` (their `run.sh` does it). Training uses bf16 on A100-class GPUs and fp16 with loss scaling on older ones; Qwen runs in fp32 where bf16 is missing, because it can overflow fp16.

Launchers for hosted GPUs (notebook packaging, cluster jobs) are not part of this repository.

Outputs go under `work/baseline/<collection>/`:

| Output | Path |
|---|---|
| BM25 pools | `bm25.top100.json` |
| TREC run files | `runs/*.run` (`dense-*.run` for first-stage retrieval, `*.maxp.run` for MaxP) |
| Scores | `eval.json` |
| Latency | `work/baseline/latency/` |
| NevIR | `work/baseline/nevir/` |

## Code

| File | Role |
|---|---|
| `encoders.py` | The model registry and its pooling, prefix and prompt conventions; batched, length-sorted scoring |
| `datasets.py` | Loaders for every collection into one shape |
| `runner.py` | BM25 pools, reranking, MaxP, dense retrieval, NevIR, latency |
| `evaluate.py` | Official metrics per collection |
| `report.py` | One `RESULTS.md` per comparison folder, plus the index and the bar to beat |
| `plan.py` | What each comparison runs, what is still missing, and running it on any CUDA machine |
| `train.py` | Training our own encoders and fine-tuning published ones on our split |
| `cli.py` | Command line (`comparison`, `train`, `pools`, `evaluate`, `report`, …) |
