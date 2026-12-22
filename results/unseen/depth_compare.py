"""Candidate depth 30 vs 100 on the 13 unseen BEIR collections (paper Appendix E). Same questions and splits at both
depths; depth 100 reuses every depth-30 score and adds the frozen reranker's scores of candidates 31-100 (d100.py).
Fixed before running:
  ranking   nDCG@10 and MRR@10 of the frozen reranker's order (graded BEIR qrels, linear gain) and recall of the pool,
            against every judged-relevant document; independent of the decision head
  decisions for each depth and head (v1; teacher head = mix@100, seeds 13-15 averaged), the offset refitted on the
            14 calibration questions of that depth; F1 of the returned set against the relevant documents in the
            depth-100 pool (the same target at both depths), count error against the model's own pool
  selection the (depth, head) with the best pooled validation F1; held-out reported for all, intervals against
            (30, v1): 2,000 resamples stratified by collection, seed 13
    PYTHONPATH=inference:training:baseline python -B results/unseen/depth_compare.py > results/unseen/depth_compare.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from adapt import KMAX, f1, fit, load  # noqa: E402
from decisionranker.decision import expected_f1_curve  # noqa: E402
from decisionranker.model import DecisionRanker, Head  # noqa: E402
from metrics import grades, ndcg_mrr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    m = DecisionRanker.load()
    hc = m.info["head"]
    teach = []
    for s in (13, 14, 15):
        h = Head(hc["dim"], hc["width"], hc["depth"], hc["heads"])
        own = h.state_dict()
        st = torch.load(ROOT / f"work/round3/replay_h100/heavy-mix-{s}.pt", map_location="cpu", weights_only=False)["_state_100"]
        h.load_state_dict({k: v for k, v in st.items() if k in own})
        teach.append(h.eval())
    heads = {"v1": [m.head], "teacher": teach}
    data = {30: load(30)[0], 100: load(100)[0]}
    trec = m.offset

    def zs(head, rows):
        out = []
        with torch.no_grad():
            for r in rows:
                base = m.A * r["R"].astype(np.float64) + m.B
                if len(r["R"]) == 0:
                    out.append(base)
                    continue
                x = torch.from_numpy(np.asarray(r["H"], np.float16).astype(np.float32))[None]
                rr = torch.from_numpy(np.asarray(r["R"], np.float32))[None]
                mk = torch.ones_like(rr, dtype=torch.bool)
                out.append(base + head(x, (rr - m.mu) / m.sd * mk, mk)[0].double().numpy())
        return out

    arms = [(d, h) for d in (30, 100) for h in heads]
    per = {a: {"validation": {}, "heldout": {}} for a in arms}             # arm -> split -> beir -> {f1, err} arrays
    rank = {d: {"validation": {}, "heldout": {}} for d in (30, 100)}        # depth -> split -> beir -> [ndcg, mrr, recall]
    for beir in data[30]:
        g = grades(beir)
        r30, r100 = data[30][beir]["rows"], data[100][beir]["rows"]
        assert [r["qid"] for r in r30] == [r["qid"] for r in r100]
        rel100 = [r["rel"] for r in r100]                                   # judged relevant within the top 100
        for d in (30, 100):
            rows = data[d][beir]["rows"]
            for split in ("validation", "heldout"):
                idx = [i for i, r in enumerate(rows) if r["split"] == split]
                if idx:
                    v = []
                    for i in idx:
                        r, gq = rows[i], g.get(rows[i]["qid"], {})
                        n, rr = ndcg_mrr([r["ids"][j] for j in r["order"]], gq)
                        v.append((n, rr, len([x for x in r["ids"] if gq.get(x, 0) > 0]) / max(len(gq), 1)))
                    rank[d][split][beir] = np.array(v)
            for hname, hs in heads.items():
                f_by, e_by = {}, {}
                for head in hs:
                    z = zs(head, rows)
                    cal = [i for i, r in enumerate(rows) if r["split"] == "calibration"]
                    c = fit([z[i] for i in cal], [rows[i]["y"] for i in cal], False, trec)[1]
                    for i, r in enumerate(rows):
                        if r["split"] == "calibration":
                            continue
                        p = 1 / (1 + np.exp(-(z[i] + c)))
                        k = int(np.argmax(expected_f1_curve(p[r["order"]], max_k=KMAX))) if len(p) else 0
                        f_by.setdefault(r["split"], []).append(f1([r["ids"][j] for j in r["order"][:k]], rel100[i]))
                        e_by.setdefault(r["split"], []).append(abs(p.sum() - len(r["rel"])))
                for split in f_by:
                    n = len(f_by[split]) // len(hs)
                    per[(d, hname)][split][beir] = (np.array(f_by[split]).reshape(len(hs), n).mean(0),
                                                    np.array(e_by[split]).reshape(len(hs), n).mean(0))
        print(beir, " ".join(f"{d}/{h} {per[(d, h)]['heldout'][beir][0].mean():.3f}" for d, h in arms),
              " nDCG 30/100", f"{rank[30]['heldout'][beir][:, 0].mean():.3f}/{rank[100]['heldout'][beir][:, 0].mean():.3f}",
              file=sys.stderr, flush=True)

    def pooled(arm, split, j):
        return float(np.concatenate([v[j] for v in per[arm][split].values()]).mean())

    def interval(xs: dict, ys: dict) -> dict:
        diff = {k: xs[k] - ys[k] for k in xs}
        n = sum(len(x) for x in diff.values())
        rng, bs = np.random.default_rng(13), np.zeros(2000)
        for x in diff.values():
            bs += x[rng.integers(len(x), size=(2000, len(x)))].sum(1) / n
        lo, hi = np.quantile(bs, [0.025, 0.975])
        return {"mean": float(sum(x.sum() for x in diff.values()) / n), "ci95": [float(lo), float(hi)]}

    key = lambda a: f"{a[0]}/{a[1]}"   # noqa: E731
    out = {"decisions": {key(a): {s: {"f1": pooled(a, s, 0), "count_mae": pooled(a, s, 1)} for s in ("validation", "heldout")} for a in arms}}
    out["ranking"] = {d: {s: {k: float(np.concatenate(list(rank[d][s].values()))[:, j].mean()) for j, k in
                              enumerate(("ndcg10", "mrr10", "recall"))} for s in ("validation", "heldout")} for d in (30, 100)}
    sel = max(arms, key=lambda a: out["decisions"][key(a)]["validation"]["f1"])
    out["selected_on_validation"] = key(sel)
    base = (30, "v1")
    out["heldout_vs_30_v1"] = {key(a): {"f1": interval({b: v[0] for b, v in per[a]["heldout"].items()},
                                                       {b: v[0] for b, v in per[base]["heldout"].items()})}
                               for a in arms if a != base}
    out["heldout_ranking_100_minus_30"] = {k: interval({b: rank[100]["heldout"][b][:, j] for b in rank[100]["heldout"]},
                                                       {b: rank[30]["heldout"][b][:, j] for b in rank[30]["heldout"]})
                                           for j, k in enumerate(("ndcg10", "mrr10", "recall"))}
    out["per_collection_heldout"] = {b: {"f1": {key(a): float(per[a]["heldout"][b][0].mean()) for a in arms},
                                         "ndcg10": {d: float(rank[d]["heldout"][b][:, 0].mean()) for d in (30, 100)},
                                         "mrr10": {d: float(rank[d]["heldout"][b][:, 1].mean()) for d in (30, 100)},
                                         "recall": {d: float(rank[d]["heldout"][b][:, 2].mean()) for d in (30, 100)}}
                                     for b in data[30]}
    print(json.dumps({k: out[k] for k in ("decisions", "ranking", "selected_on_validation", "heldout_vs_30_v1",
                                          "heldout_ranking_100_minus_30")}, indent=1), file=sys.stderr)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
