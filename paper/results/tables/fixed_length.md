# Fixed vs. chosen return length on DL19+20 (97 queries; post-hoc, no training or selection on DL19/20)

Best fixed length on DL22+23: k = 8. Empty pools: 2 of 97; always predicting 'answerable' scores answerability Brier 0.0206.

| policy | F1 | DL19 | DL20 | vs. fixed 10 [95% CI] | mean k | k = 10 | false abstain | missed empty |
|---|---|---|---|---|---|---|---|---|
| fixed 10 | 0.484 | 0.454 | 0.509 | +0.000 [+0.000, +0.000] | 10.00 | 100% | 0 | 2 |
| fixed 8 (best on DL22+23) | 0.465 | 0.428 | 0.494 | -0.020 [-0.033, -0.006] | 8.00 | 0% | 0 | 2 |
| offset + expected F1 | 0.507 | 0.466 | 0.540 | +0.023 [-0.000, +0.047] | 8.38 | 67% | 2 | 2 |
| DecisionRanker + expected F1 | 0.499 | 0.457 | 0.533 | +0.014 [-0.011, +0.042] | 7.96 | 53% | 1 | 2 |
| oracle (best prefix per query) | 0.595 | 0.544 | 0.636 | +0.111 [+0.073, +0.154] | 7.66 | 38% | 1 | 0 |
