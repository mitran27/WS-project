# Part I: bi-encoders vs cross-encoders

The course's Project 16 study. Every model reranks exactly the same candidates, so differences come from the encoder alone: BM25's top 100 from our index (MS MARCO dev, BEIR, BRIGHT, FreshStack, the course-subset TREC DL runs), or, on TREC DL's full collections, the official lists (top 1,000 passages, top 100 documents).

- **Published encoders:** eleven bi- and cross-encoders plus ColBERTv2, from their released weights at pinned revisions.
- **Our own encoders:** a ModernBERT bi-encoder and cross-encoder on the same backbone, data and hard negatives, then with identical supervision (comparison 12) and distilled from Ettin-400m (comparison 13).
- **Data:** MS MARCO dev, TREC DL 2019/2020 (passages and documents), BEIR, BRIGHT, FreshStack, NevIR and query typos.

```bash
python part1_encoders/run.py                       # the 13 comparisons and their result files
python part1_encoders/run.py report                # every results table, from the stored runs (CPU)
python part1_encoders/run.py comparison 05-trained-bi-vs-cross   # run what is missing for one comparison (GPU)
```

The code is in [`src/baseline`](../src/baseline), with one folder per comparison under [`comparisons/`](../src/baseline/comparisons), each holding a README, its `RESULTS.md` and its `run.sh`. Paper: Section 4.
