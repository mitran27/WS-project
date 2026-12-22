# Training seeds of our ModernBERT pair

**Question.** How much of the bi- vs cross-encoder gap of comparison 05 could be training noise?

| | |
|---|---|
| Compared | ours-modernbert-bi and ours-modernbert-ce trained with seeds 13 (the main models), 14 and 15. |
| Held fixed | Everything but the seed: data, recipe, steps, validation-based checkpoint choice. |
| Data | MS MARCO dev and TREC DL 2019/2020 (course subset), the five BEIR sets of comparison 02, and the typo queries of comparison 09. |
| Metrics | Each measure's mean ± standard deviation over seeds, and the cross − bi gap paired by seed. |

## Run

```bash
python main.py baseline train ours-modernbert-bi-s14   # and -s15, ours-modernbert-ce-s14, -s15
sh baseline/baseline/comparisons/10-training-seeds/run.sh
```

## Results

[`RESULTS.md`](RESULTS.md), rebuilt by `baseline report`.
