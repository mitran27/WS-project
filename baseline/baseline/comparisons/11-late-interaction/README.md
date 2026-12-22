# Late interaction: ColBERTv2 as a third architecture

**Question.** Where does a late-interaction model sit between bi-encoders and cross-encoders, in quality, robustness and cost?

| | |
|---|---|
| Compared | ColBERTv2 (`colbert-ir/colbertv2.0`, BERT-base, trained on MS MARCO with cross-encoder distillation; Santhanam et al. 2022) against the best published bi-encoder and cross-encoder on each collection. |
| How it scores | Query and passage are encoded separately, like a bi-encoder, but every token keeps a 128-d vector; the score is MaxSim, each query token's best match in the passage, summed (Khattab & Zaharia 2020). Its own settings: queries padded to 32 tokens with [MASK], documents cut to 180 tokens, punctuation masked. |
| Held fixed | The candidates: the same BM25 pools every other model reranks. |
| Data | Every collection of comparisons 01, 02, 04, 08 and 09: MS MARCO dev, TREC DL (course subset, full collection, documents), 13 BEIR sets, BRIGHT, FreshStack, BRIGHT long documents (FirstP and MaxP), NevIR, TREC DL with typos. |
| Metrics | Each collection's main metric, a paired bootstrap on TREC DL 2019+2020 against the best bi- and cross-encoder, and latency with and without stored passage vectors. |
| Not covered | First-stage retrieval over whole corpora (needs a PLAID index; outside this study). |

## Run

```bash
sh baseline/baseline/comparisons/11-late-interaction/run.sh
```

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`.
