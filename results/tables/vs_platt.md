# DecisionRanker's decisions vs. the reranker's MS MARCO calibration on DL19+20 (97 queries; post hoc on the locked predictions)

Reproduces the locked table first. Paired differences of seed-averaged per-query scores; year-stratified bootstrap over queries, 10,000 resamples. The offset row is DecisionRanker with its learned residual at zero.

| contrast | measure | difference | 95% interval |
|---|---|---|---|
| DecisionRanker - Platt | count MAE | -5.332 | [-6.906, -3.699] |
| DecisionRanker - Platt | F1 | +0.183 | [+0.135, +0.237] |
| DecisionRanker - Platt | passage Brier | -0.059 | [-0.075, -0.043] |
| DecisionRanker - Platt | answerability Brier | -0.079 | [-0.116, -0.045] |
| offset - Platt | count MAE | -5.595 | [-7.702, -3.448] |
| offset - Platt | F1 | +0.192 | [+0.137, +0.250] |
| offset - Platt | passage Brier | -0.062 | [-0.082, -0.042] |
| offset - Platt | answerability Brier | -0.078 | [-0.115, -0.043] |
| DecisionRanker - always 8 (best fixed length on DL22/23) | F1 | +0.034 | [+0.010, +0.058] |
