# Risk-coverage of selective answering on DL19+20 (97 queries; post hoc on the locked predictions)

Each model answers with its best non-empty prefix; risk = 1 - mean realized F1 of the answered queries. AURC = mean risk over the 97 coverage levels (lower is better). Orderings: expected-utility advantage over abstaining (the proposal's sweep), answerability, maximum passage probability.

| model | risk at full coverage | own coverage (k > 0) | AURC: advantage | AURC: answerability | AURC: max p | oracle AURC | risk at 50%: advantage / answerability / max p |
|---|---|---|---|---|---|---|---|
| Platt (MS MARCO calib) | 0.597 | 72% | 0.496 | 0.585 | 0.518 | 0.377 | 0.526 / 0.518 / 0.533 |
| Platt + DL22/23 offset | 0.484 | 98% | 0.349 | 0.540 | 0.423 | 0.284 | 0.336 / 0.484 / 0.442 |
| DecisionRanker (seeds 13-15) | 0.494 | 98% | 0.356 | 0.545 | 0.422 | 0.292 | 0.353 / 0.481 / 0.432 |

Paired AURC differences (year-stratified bootstrap over queries, 2,000 resamples):

| contrast | difference | 95% interval |
|---|---|---|
| head - offset | +0.007 | [-0.005, +0.018] |
| head - Platt | -0.140 | [-0.192, -0.095] |
| head: advantage - answerability | -0.189 | [-0.238, -0.136] |
| head: advantage - max p | -0.067 | [-0.099, -0.038] |

Answerability as a confidence signal, head, seeds 13 / 14 / 15 (top quarter = the 24 most answerable queries):

| answerability > 0.999 | median relevant: top quarter / rest | mean F1: top quarter / rest |
|---|---|---|
| 80 of 97 | 20 / 9 | 0.381 / 0.553 |
| 78 of 97 | 18 / 9 | 0.391 / 0.545 |
| 75 of 97 | 18 / 9 | 0.391 / 0.535 |
