"""How much of the refitted offset's gain over a fixed length comes from choosing the length, once the decision
to answer is held constant? Comparator: where v1 (refitted offset) abstains, take its own F1; elsewhere take the
calibration-best fixed length. Held-out queries of adapt.json; 2,000 bootstrap resamples within collections, seed 13.

    python -B results/unseen/abstain_fixed.py > results/unseen/abstain_fixed.json
"""
import json
from pathlib import Path

import numpy as np

a = json.loads((Path(__file__).resolve().parent / "adapt.json").read_text())
rows = [r for r in a["per_query"] if r["split"] == "heldout"]
by = {}
for r in rows:
    comp = r["f1"]["offset"] if r["k"]["offset"] == 0 else r["f1"]["fixed"]
    by.setdefault(r["beir"], []).append((r["f1"]["offset"], comp))
n = len(rows)
diff = {b: np.array([x - y for x, y in v]) for b, v in by.items()}
rng, bs = np.random.default_rng(13), np.zeros(2000)
for b in sorted(diff):
    x = diff[b]
    bs += x[rng.integers(len(x), size=(2000, len(x)))].sum(1) / n
print(json.dumps({"queries": n, "v1_f1": float(np.mean([x for v in by.values() for x, _ in v])),
                  "fixed_with_v1_abstentions_f1": float(np.mean([y for v in by.values() for _, y in v])),
                  "difference": {"mean": float(sum(x.sum() for x in diff.values()) / n),
                                 "ci95": [float(q) for q in np.quantile(bs, [0.025, 0.975])]}}, indent=1))
