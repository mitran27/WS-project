# Cross-Encoders vs Bi-Encoders: Retrieval Quality and Robustness Across Collections

*NYU CS 6913 Web Search Engines · Project 16 · Phase 0 (baseline study)*

Release 1.0.0: the course's Project 16 done as described, comparing published transformer bi-encoders and cross-encoders on MS MARCO and their transfer to BEIR, BRIGHT, FreshStack and NevIR.

## Findings

- In domain, cross-encoders lead: bge-reranker-base 0.635 vs e5-base 0.605 dev MRR@10.
- Out of domain, bi-encoder bge-base is best on BRIGHT, FreshStack, long documents.
- Cross-encoders keep the lead on BEIR (+0.009), NevIR negation (+0.282).
- Models trained only on MS MARCO transfer worst; broadly trained models are the robust ones.
- Same backbone and data: our cross-encoder beats our bi-encoder by +0.089 dev MRR@10.
- Cost: 36–480 ms per query to rerank 100 on a T4; bi-encoders with stored vectors 5–8 ms.

Full answer to *which methods are more robust*: Cross-encoders win in domain (best vs best: +0.031 dev MRR@10), but the lead does not hold everywhere. Out of domain (best cross-encoder minus best bi-encoder): BEIR +0.009, BRIGHT -0.021, FreshStack -0.048, long documents -0.007, NevIR negation +0.282. A bi-encoder is best on BRIGHT, FreshStack, long documents (bge-base); cross-encoders keep the lead on BEIR, NevIR negation. For both architectures, models trained only on MS MARCO transfer worst (transfer ratio: MS MARCO only bi -0.16; MS MARCO only cross 0.13; broad bi 0.26; broad cross 0.20; §4.3). Details in `deliverables/REPORT.pdf`.

## Contents

| Path | What it is |
|---|---|
| `deliverables/REPORT.pdf`, `deliverables/REPORT.md` | The report |
| `deliverables/slides.pptx` | The presentation |
| `deliverables/results.json` | The numbers behind the slides and the report's findings |
| `baseline/` | All code: datasets, encoders, reranking, training, evaluation, report generation |
| `baseline/comparisons/<NN-name>/` | One folder per comparison: question (`README.md`), command (`run.sh`), results (`RESULTS.md`) |
| `baseline/RESULTS.md` | Every table in one file, including the bar to beat on each collection |
| `src/rerank/` | Shared data, BM25 and metric code the baseline uses |
| `data/external/MANIFEST.json` | Pinned revisions of BEIR, BRIGHT, FreshStack and NevIR |
| `PROJECT16.md` | The course's Project 16 description and how each part is covered |

Run files (every model's ranking, ids and scores only) and per-query metrics are attached to the GitHub release as `wsfinal-p0-baseline-20261129.zip`, uncompressed.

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

## Reproducing

```bash
uv sync --extra baseline                        # Python 3.12 environment (pyproject.toml)
python -m baseline pools                        # BM25 candidate pools (CPU)
python -m baseline comparison 01-pretrained-bi-vs-cross   # on any CUDA machine (we used Kaggle T4 x2)
python -m baseline report                       # rebuild every RESULTS.md
bash baseline/deliver/build.sh                  # report, slides and the results archive
```

Data are not included: MS MARCO and the course subset are licensed for non-commercial research and are downloaded from their official sources; BEIR, BRIGHT, FreshStack and NevIR from their releases (revisions pinned in `data/external/MANIFEST.json`).

Built 2026-11-29. Mitran Ramesh Kumar and Sanchusri Kavitha Babu.
