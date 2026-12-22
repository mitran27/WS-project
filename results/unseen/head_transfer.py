"""Does the candidate-aware head transfer to unseen collections? Same 13 BEIR collections and splits as adapt.py.
Two decision models, each with its one offset refitted by cross-entropy on the 14 calibration queries:
    head      the released model: logit = A r + B + c + head(all candidates)
    no_head   the same calibration without the head: logit = A r + B + c   (the "offset" baseline of the paper)
Reported on validation (50) and held-out (up to 50) queries: F1 of the returned set and count error.
    PYTHONPATH=inference:training:baseline python -B results/unseen/head_transfer.py > results/unseen/head_transfer.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from adapt import KMAX, f1, fit, load  # noqa: E402
from decisionranker.decision import expected_f1_curve  # noqa: E402
from decisionranker.model import DecisionRanker  # noqa: E402


def main() -> None:
    data, trec = load()
    m = DecisionRanker.load()
    out, pooled = {"collections": {}}, {s: {v: {"f1": [], "mae": []} for v in ("head", "no_head")} for s in ("validation", "heldout")}
    groups = {}
    for beir, d in data.items():
        for r in d["rows"]:
            r["z_nohead"] = m.A * r["R"].astype(np.float64) + m.B
        cal = [r for r in d["rows"] if r["split"] == "calibration"]
        c = {"head": fit([r["z"] for r in cal], [r["y"] for r in cal], False, trec)[1],
             "no_head": fit([r["z_nohead"] for r in cal], [r["y"] for r in cal], False, trec)[1]}
        res = {}
        for split in ("validation", "heldout"):
            rows = [r for r in d["rows"] if r["split"] == split]
            res[split] = {}
            for v, key in (("head", "z"), ("no_head", "z_nohead")):
                fs, ms = [], []
                for r in rows:
                    p = 1 / (1 + np.exp(-(r[key] + c[v])))
                    k = int(np.argmax(expected_f1_curve(p[r["order"]], max_k=KMAX)))
                    fs.append(f1([r["ids"][i] for i in r["order"][:k]], r["rel"]))
                    ms.append(abs(p.sum() - len(r["rel"])))
                pooled[split][v]["f1"] += fs
                pooled[split][v]["mae"] += ms
                if split == "heldout":
                    groups.setdefault(beir, {})[v] = (np.array(fs), np.array(ms))
                res[split][v] = {"f1": float(np.mean(fs)) if fs else None, "count_mae": float(np.mean(ms)) if ms else None}
        out["collections"][beir] = {"name": d["name"], "offset": c, **res}
        h = res["heldout"]
        print(f"{d['name']:14s} F1 head {h['head']['f1']:.3f} no_head {h['no_head']['f1']:.3f}   MAE head "
              f"{h['head']['count_mae']:.2f} no_head {h['no_head']['count_mae']:.2f}", file=sys.stderr, flush=True)
    out["pooled"] = {s: {v: {k: float(np.mean(x)) for k, x in dd.items()} for v, dd in pv.items()} for s, pv in pooled.items()}

    def interval(j):
        diff = {k: g["head"][j] - g["no_head"][j] for k, g in groups.items()}
        n = sum(len(x) for x in diff.values())
        rng, bs = np.random.default_rng(13), np.zeros(2000)
        for x in diff.values():
            bs += x[rng.integers(len(x), size=(2000, len(x)))].sum(1) / n
        lo, hi = np.quantile(bs, [0.025, 0.975])
        return {"mean": float(sum(x.sum() for x in diff.values()) / n), "ci95": [float(lo), float(hi)]}
    out["heldout_head_minus_no_head"] = {"f1": interval(0), "count_mae": interval(1)}
    print(json.dumps({k: out[k] for k in ("pooled", "heldout_head_minus_no_head")}, indent=1), file=sys.stderr)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
