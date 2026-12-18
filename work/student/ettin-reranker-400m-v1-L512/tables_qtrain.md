# Count-student experiment: ettin-reranker-400m-v1-L512 (trained on qtrain, 11991 pools)

shift3 +1.8723. Students (API window) feed a count prior (weight fitted on DL22/23). Selection DL21 with the offset guards. Test columns sealed.

| row | seldev teacher MSE | prior w (seeds) | DL21 MAE | DL21 F1 | guards | beats shift3 on DL21 |
|---|---|---|---|---|---|---|
| offset | nan | - | 9.393 | 0.460 | ok | False |
| shift3 | nan | - | 8.964 | 0.453 | fail | False |
| g0-teacher | 0.0362 | +1.15, +1.03, +1.04 | 8.936 | 0.472 | ok | True |
| g0-labels | 0.2275 | +0.29, +0.30, +0.28 | 9.649 | 0.456 | fail | False |
| g0-shuffled | 0.1244 | +0.93, +0.96, +0.91 | 10.363 | 0.463 | fail | False |
| g2-teacher | 0.0281 | +1.40, +1.12, +1.09 | 8.844 | 0.474 | ok | True |
| g2-labels | 0.2270 | +0.34, +0.33, +0.34 | 9.735 | 0.454 | fail | False |
| g2-shuffled | 0.1200 | +0.96, +0.99, +0.99 | 10.381 | 0.463 | fail | False |
