# Diversity head on DL21-23 (plan: plan.md)

211 test-year queries (each year tested once, everything fitted on the other two), seeds 13-17 averaged per query. k is fixed by the released expected-F1 rule; the arms only change which passages fill it.

| Arm | Distinct relevant classes | Lists with a repeat | F1 | nDCG@10 | Mean k |
|---|---:|---:|---:|---:|---:|
| A: original order | 3.148 | 44.5% | 0.4464 | 0.7354 | 6.36 |
| B: TF-IDF suppression | 3.361 | 0.0% | 0.4220 | 0.7068 | 6.36 |
| C: greedy rule, TF-IDF, lambda 0.5 | 3.216 | 36.3% | 0.4382 | 0.7261 | 6.36 |
| D: replace a repeat (tau fitted) | 3.261 | 32.2% | 0.4422 | 0.7327 | 6.36 |
| E: diversity head (lambda fitted) | 3.262 | 33.0% | 0.4406 | 0.7295 | 6.36 |
| P: replace a repeat, NIST's own classes (a perfect detector, tau of D) | 3.260 | 32.2% | 0.4419 | 0.7326 | 6.36 |
| E_stop: diversity head, stopping by expected new classes | 3.287 | 27.0% | 0.4346 | 0.7295 | 6.36 |

| Contrast | Distinct relevant classes | F1 | nDCG@10 | Mean k |
|---|---|---|---|---|
| E - A | +0.114 [+0.057, +0.180] | -0.0058 [-0.0136, -0.0004] | -0.0059 [-0.0108, -0.0023] | +0.00 [+0.00, +0.00] |
| E - D | +0.001 [-0.044, +0.046] | -0.0016 [-0.0087, +0.0046] | -0.0032 [-0.0075, +0.0000] | +0.00 [+0.00, +0.00] |
| D - A | +0.113 [+0.058, +0.180] | -0.0042 [-0.0091, +0.0005] | -0.0027 [-0.0053, -0.0003] | +0.00 [+0.00, +0.00] |
| P - A | +0.112 [+0.055, +0.180] | -0.0045 [-0.0093, +0.0001] | -0.0028 [-0.0053, -0.0004] | +0.00 [+0.00, +0.00] |
| C - A | +0.068 [-0.004, +0.143] | -0.0082 [-0.0151, -0.0022] | -0.0093 [-0.0141, -0.0050] | +0.00 [+0.00, +0.00] |
| B - A | +0.213 [+0.133, +0.301] | -0.0244 [-0.0366, -0.0137] | -0.0286 [-0.0381, -0.0197] | +0.00 [+0.00, +0.00] |
| E_stop - A | +0.139 [+0.040, +0.239] | -0.0118 [-0.0317, +0.0077] | -0.0059 [-0.0108, -0.0023] | -0.00 [-0.23, +0.21] |

Rule (plan.md): FAIL
- E - A distinct: lower end above 0: yes
- E - D distinct: mean above 0: yes
- E - A F1: mean at least -0.005: no
- E - A nDCG@10: mean at least -0.005: no

| Test year | tau (D) | lambda (E) | Head AUC | TF-IDF cosine AUC | Vector cosine AUC | Head Brier | Same-class pairs | TF-IDF > 0.8: precision | recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dl21 | 0.1 | 0.8 | 1.000 | 1.000 | 1.000 | 0.0002 | 1.80% | 0.904 | 1.000 |
| dl22 | 0.05 | 0.3 | 0.966 | 1.000 | 1.000 | 0.0008 | 0.88% | 0.864 | 0.959 |
| dl23 | 0.1 | 0.3 | 1.000 | 1.000 | 0.999 | 0.0006 | 0.83% | 0.816 | 1.000 |

Pairs: all pairs within the first 30 candidates. The head refitted on all three years (91,785 pairs, 1,004 same-class) would use lambda 0.5; it is not released because the rule failed. Arm D refitted on all three years uses tau 0.1: the released, off-by-default diversify switch (tau 0.1). Arm P is a ceiling for any duplicate detector, not a method.
