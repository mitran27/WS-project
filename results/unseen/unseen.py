"""Decisions on unseen collections (paper Section 5.8): SciFact, NFCorpus and FiQA, none used in Part II training.

    PYTHONPATH=inference:training:baseline .venv/bin/python -B results/unseen/unseen.py > results/unseen/unseen.json

Per collection (inference/decisionranker/app/domains.py): BM25's top 30, the frozen Ettin-400m, the released DecisionRanker
head. The one offset is refitted on 14 labelled calibration queries; 50 other test queries are held out. On each
held-out query we compare the returned set of three policies: the released TREC DL offset (no adaptation), the refitted
offset, and the fixed list length with the best mean F1 on the 14 calibration queries. Relevant = judged relevant by
BEIR and inside the top 30; returning nothing scores 1 exactly when no such document exists. Count error: |expected
count - judged relevant in the top 30|. Paired 95% intervals: 2,000 query resamples, stratified by collection, seed 13.
Post hoc; nothing here selects or changes the released model. Scores are cached in work/search_app/<key>/.
"""
import json
import sys

import numpy as np
import torch

from decisionranker.app.domains import all_domains, extra_domains
from decisionranker.model import KMAX, DecisionRanker


def f1(returned: list, rel: set) -> float:
    if not returned and not rel:
        return 1.0
    if not returned or not rel:
        return 0.0
    return 2 * len(set(returned) & rel) / (len(returned) + len(rel))


def main() -> None:
    torch.set_num_threads(8)
    m = DecisionRanker.load()
    trec = m.offset
    out, rows = {"model": f'{m.info["name"]} {m.info["version"]}', "trec_dl_offset": trec, "collections": {}}, []
    doms = all_domains() + (extra_domains() if "--all" in sys.argv else [])
    for d in doms:
        print(f"{d.name} ...", file=sys.stderr, flush=True)
        d.load()
        cal = d.pools(m, d.calibration, "calibration")
        refit = m.recalibrate([(H, R, y) for _, H, R, y in cal], f"{d.name} ({len(cal)} labelled queries)")
        m.offset = trec
        # the best fixed length on the calibration queries (k = 1..10, reranker order)
        def fixed_f1(ids, R, rel, k):
            order = np.argsort(-np.asarray(R, np.float64), kind="stable")
            return f1([ids[i] for i in order[:k]], rel)
        best_k = max(range(1, KMAX + 1), key=lambda k: np.mean([fixed_f1(ids, R, set(np.array(ids)[y > 0]), k)
                                                                 for ids, H, R, y in cal]))
        held = d.pools(m, d.heldout, "heldout")
        per = []
        for x, (ids, H, R, y) in zip(d.heldout, held):
            rel = {i for i, t in zip(ids, y) if t > 0}
            r = {"qid": x["id"], "relevant_in_pool": len(rel)}
            for name, off in (("trec_dl", trec), ("refit", refit)):
                m.offset = off
                o = m.decide(H, R, ids)
                r[name] = {"k": o["return_count"], "f1": f1(o["returned"], rel),
                           "count_err": abs(o["expected_count"] - len(rel))}
            m.offset = trec
            r["fixed"] = {"k": best_k, "f1": fixed_f1(ids, R, rel, best_k)}
            per.append(r)
            rows.append((d.key, r))
        mean = lambda pol, key: float(np.mean([r[pol][key] for r in per]))   # noqa: E731
        out["collections"][d.key] = {
            "name": d.name, "beir": d.beir, "candidates": d.depth, "calibration_split": d.calib_split,
            "offset_refit": refit, "best_fixed_k_on_calibration": best_k, "heldout_queries": len(per),
            "empty_pools": sum(r["relevant_in_pool"] == 0 for r in per),
            "mean_relevant_in_pool": float(np.mean([r["relevant_in_pool"] for r in per])),
            "f1": {p: mean(p, "f1") for p in ("trec_dl", "refit", "fixed")},
            "count_mae": {p: mean(p, "count_err") for p in ("trec_dl", "refit")},
            "mean_k": {p: mean(p, "k") for p in ("trec_dl", "refit", "fixed")},
            "abstain": {p: float(np.mean([r[p]["k"] == 0 for r in per])) for p in ("trec_dl", "refit")},
            "per_query": per}
        print(f"{d.name}: offset {refit:.3f}, best fixed k {best_k}, F1 trec {mean('trec_dl', 'f1'):.3f} "
              f"refit {mean('refit', 'f1'):.3f} fixed {mean('fixed', 'f1'):.3f}", file=sys.stderr, flush=True)
        d.index = d.offsets = d.titles = None          # free the big corpora before the next collection

    rng = np.random.default_rng(13)
    keys = sorted({k for k, _ in rows})
    groups = {k: [r for kk, r in rows if kk == k] for k in keys}

    def interval(a: str, b: str, metric: str) -> dict:
        diff = {k: np.array([r[a][metric] - r[b][metric] for r in g]) for k, g in groups.items()}
        n = sum(len(v) for v in diff.values())
        point = float(sum(v.sum() for v in diff.values()) / n)
        bs = np.zeros(2000)
        for v in diff.values():
            bs += v[rng.integers(len(v), size=(2000, len(v)))].sum(1) / n
        lo, hi = np.quantile(bs, [0.025, 0.975])
        return {"mean": point, "ci95": [float(lo), float(hi)]}

    out["pooled"] = {
        "queries": len(rows),
        "f1": {p: float(np.mean([r[p]["f1"] for _, r in rows])) for p in ("trec_dl", "refit", "fixed")},
        "count_mae": {p: float(np.mean([r[p]["count_err"] for _, r in rows])) for p in ("trec_dl", "refit")},
        "refit_minus_trec_f1": interval("refit", "trec_dl", "f1"),
        "refit_minus_fixed_f1": interval("refit", "fixed", "f1"),
        "refit_minus_trec_count_err": interval("refit", "trec_dl", "count_err")}
    print(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
