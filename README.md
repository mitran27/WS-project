# Cross-Encoders vs Bi-Encoders: Retrieval Quality and Robustness Across Collections

*NYU CS 6913 Web Search Engines · Project 16 · Phase 0 (baseline study)*

This branch is Part I of our Project 16 submission (Part I of the report): the course's Project 16 done as described, comparing published transformer bi-encoders and cross-encoders on TREC DL (full MS MARCO collections, passages and documents) and their transfer to 13 BEIR sets, BRIGHT, FreshStack and NevIR, with our own encoders on two backbones.

## Contents

| Path | What it is |
|---|---|
| `deliverables/REPORT.pdf`, `deliverables/REPORT.md` | The full Part I study report (15 Dec 2026); the final report's Part I condenses it |
| `baseline/` | All code: datasets, encoders, reranking, training, evaluation, report generation |
| `baseline/comparisons/<NN-name>/` | One folder per comparison: question (`README.md`), command (`run.sh`), results (`RESULTS.md`) |
| `baseline/RESULTS.md` | Every table in one file, including the bar to beat on each collection |
| `src/rerank/` | Shared data, BM25 and metric code the baseline uses |
| `data/external/MANIFEST.json` | Pinned revisions and checksums of every external collection |
| `PROJECT16.md` | The course's Project 16 description and how each part is covered |
| `deliverables/results.json` | The numbers behind the report |

Per-query metrics (`results/<collection>/eval.json`) are in the code archive submitted on Brightspace; Kaggle launchers (`experiments/kaggle/`) are in the archive too and stay out of git.

## Comparisons

| Folder | Question |
|---|---|
| `01-pretrained-bi-vs-cross` | Published bi- vs cross-encoders on MS MARCO and TREC DL |
| `02-transfer-robustness` | MS MARCO-trained models on BEIR, BRIGHT, FreshStack, NevIR; which are robust |
| `03-first-stage-retrieval` | Bi-encoders as retrievers vs BM25 (Recall@100) |
| `04-document-ranking` | Long documents: FirstP vs MaxP |
| `05-trained-bi-vs-cross` | Our own ModernBERT bi vs cross (same data) and a Qwen3-0.6B reranker |
| `06-efficiency` | Latency and GPU memory |
| `07-finetuned-existing` | Published models fine-tuned on our data: data vs architecture |
| `08-standard-benchmarks` | TREC DL on the full MS MARCO collections (passages, documents), 13 BEIR sets |
| `09-query-typos` | Robustness to one typo per query |
| `10-training-seeds` | Our ModernBERT pair over three training seeds |
| `11-late-interaction` | ColBERTv2 (late interaction) as a third architecture, on every collection |

## Reproducing

```bash
uv sync --extra baseline                        # Python 3.12 environment (pyproject.toml)
python -m baseline fetch msmarco-full msmarco-doc beir-extra   # TREC DL full collections, 8 more BEIR sets
python -m baseline pools                        # BM25 candidate pools (CPU)
python -m baseline comparison 01-pretrained-bi-vs-cross   # any CUDA machine; or on Kaggle:
python experiments/kaggle/kaggle_eval.py push 02-transfer-robustness --user <kaggle-user>
python -m baseline report                       # rebuild every RESULTS.md
bash baseline/deliver/build.sh                  # the Part I report
```

Data are not included: MS MARCO and the course subset are licensed for non-commercial research and are downloaded from their official sources; BEIR, BRIGHT, FreshStack and NevIR from their releases (revisions pinned in `data/external/MANIFEST.json`).

Built 2026-12-15. Mitran Ramesh Kumar and Sanchusri Kavitha Babu.
