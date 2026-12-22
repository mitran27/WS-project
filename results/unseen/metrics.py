"""Every ranking and decision metric on the 13 unseen BEIR collections (validation and held-out questions), for the
paper's improvement plan and Appendix E. Same splits, cached GPU scores and offset refit as adapt.py.
Ranking (frozen reranker vs. BM25's own order; graded BEIR qrels, linear gain as pytrec_eval): nDCG@10, MRR@10,
Recall@30 (of all judged-relevant documents). Decisions, for the TREC offset, the refitted offset (released head v1)
and the teacher head (mix@100, mean over seeds 13-15), each refit on the 14 calibration questions:
F1 of the returned set, count error, ECE (10 equal-width bins over candidates) and Brier score of the probabilities,
answerability AUC and Brier (is any candidate relevant?), abstention precision and recall (empty pools), AURC
(queries answered in decreasing answer margin, each with its best non-empty prefix; risk = 1 - mean F1).
    PYTHONPATH=inference:training:baseline python -B results/unseen/metrics.py > results/unseen/metrics.json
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

ROOT = Path(__file__).resolve().parents[2]
BEIR = ROOT / "data" / "external" / "beir"


def grades(beir: str) -> dict:
    g = {}
    with open(BEIR / beir / "qrels" / "test.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            q, d, s = line.rstrip("\n").split("\t")
            if int(s) > 0:
                g.setdefault(q, {})[d] = int(s)
    return g


def ndcg_mrr(ranked: list, g: dict) -> tuple[float, float]:
    dcg = sum(g.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sorted(g.values(), reverse=True)[:10]
    idcg = sum(x / np.log2(i + 2) for i, x in enumerate(ideal))
    rr = next((1 / (i + 1) for i, d in enumerate(ranked[:10]) if g.get(d, 0) > 0), 0.0)
    return (dcg / idcg if idcg else 0.0), rr


def auc(score: np.ndarray, label: np.ndarray) -> float | None:
    pos, neg = score[label == 1], score[label == 0]
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    for v in np.unique(allv):                     # average ranks for ties
        idx = allv == v
        ranks[idx] = ranks[idx].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).sum() for i in range(bins) if (b == i).any()) / len(p))


def decision_metrics(rows: list, ps: list) -> dict:
    f, err, pp, yy, ans, has, k0, margin, bestnz = [], [], [], [], [], [], [], [], []
    for r, p in zip(rows, ps):
        o = r["order"]
        curve = expected_f1_curve(p[o], max_k=KMAX) if len(p) else np.array([1.0])
        k = int(np.argmax(curve))
        f.append(f1([r["ids"][i] for i in o[:k]], r["rel"]))
        err.append(abs(p.sum() - len(r["rel"])))
        pp.append(p)
        yy.append(r["y"])
        ans.append(float(-np.expm1(np.log1p(-np.clip(p, 0, 1 - 1e-15)).sum())) if len(p) else 0.0)
        has.append(1 if r["rel"] else 0)
        k0.append(k == 0)
        if len(curve) > 1:
            kb = 1 + int(np.argmax(curve[1:]))
            margin.append(float(curve[1:].max() - curve[0]))
            bestnz.append(f1([r["ids"][i] for i in o[:kb]], r["rel"]))
        else:
            margin.append(-1.0)
            bestnz.append(0.0)
    p, y, ans, has, k0 = np.concatenate(pp), np.concatenate(yy), np.array(ans), np.array(has), np.array(k0)
    order = np.argsort(-np.array(margin), kind="stable")
    risk = 1 - np.cumsum(np.array(bestnz)[order]) / np.arange(1, len(order) + 1)
    return {"f1": float(np.mean(f)), "count_mae": float(np.mean(err)), "ece": ece(p, y), "brier": float(np.mean((p - y) ** 2)),
            "answerability_auc": auc(ans, has), "answerability_brier": float(np.mean((ans - has) ** 2)),
            "abstain_rate": float(k0.mean()),
            "abstain_precision": float((k0 & (has == 0)).sum() / max(k0.sum(), 1)),
            "abstain_recall": float((k0 & (has == 0)).sum() / max((has == 0).sum(), 1)),
            "aurc": float(risk.mean())}


def main() -> None:
    data, trec = load()
    m = DecisionRanker.load()
    hc = m.info["head"]
    teach = []
    for s in (13, 14, 15):
        h = Head(hc["dim"], hc["width"], hc["depth"], hc["heads"])
        own = h.state_dict()
        st = torch.load(ROOT / f"work/round3/replay_h100/heavy-mix-{s}.pt", map_location="cpu", weights_only=False)["_state_100"]
        h.load_state_dict({k: v for k, v in st.items() if k in own})
        teach.append(h.eval())

    def zs(head, rows):
        out = []
        with torch.no_grad():
            for r in rows:
                base = m.A * r["R"].astype(np.float64) + m.B
                if head is None or len(r["R"]) == 0:
                    out.append(base)
                    continue
                x = torch.from_numpy(np.asarray(r["H"], np.float16).astype(np.float32))[None]
                rr = torch.from_numpy(np.asarray(r["R"], np.float32))[None]
                mk = torch.ones_like(rr, dtype=torch.bool)
                out.append(base + head(x, (rr - m.mu) / m.sd * mk, mk)[0].double().numpy())
        return out

    out = {"collections": {}, "pooled": {}}
    acc = {s: {"rank": [], "dec": {}} for s in ("validation", "heldout")}
    for beir, d in data.items():
        g = grades(beir)
        rows = d["rows"]
        cal = [i for i, r in enumerate(rows) if r["split"] == "calibration"]
        variants = {"trec": [(zs(m.head, rows), trec)]}
        z1 = zs(m.head, rows)
        variants["refit_v1"] = [(z1, fit([z1[i] for i in cal], [rows[i]["y"] for i in cal], False, trec)[1])]
        variants["refit_teacher"] = []
        for h in teach:
            z = zs(h, rows)
            variants["refit_teacher"].append((z, fit([z[i] for i in cal], [rows[i]["y"] for i in cal], False, trec)[1]))
        res = {}
        for split in ("validation", "heldout"):
            idx = [i for i, r in enumerate(rows) if r["split"] == split]
            if not idx:
                continue
            rk = []
            for i in idx:
                r, gq = rows[i], g.get(rows[i]["qid"], {})
                bm = r["ids"]
                rr = [r["ids"][j] for j in r["order"]]
                n1, m1 = ndcg_mrr(bm, gq)
                n2, m2 = ndcg_mrr(rr, gq)
                rec = len([x for x in bm if gq.get(x, 0) > 0]) / max(len(gq), 1)
                rk.append((n1, m1, n2, m2, rec))
            rk = np.array(rk)
            acc[split]["rank"].append(rk)
            res[split] = {"bm25": {"ndcg10": float(rk[:, 0].mean()), "mrr10": float(rk[:, 1].mean())},
                          "reranker": {"ndcg10": float(rk[:, 2].mean()), "mrr10": float(rk[:, 3].mean())},
                          "recall30": float(rk[:, 4].mean())}
            for v, lst in variants.items():
                ms = [decision_metrics([rows[i] for i in idx], [1 / (1 + np.exp(-(z[i] + c))) for i in idx]) for z, c in lst]
                res[split][v] = {k: (float(np.mean([x[k] for x in ms])) if ms[0][k] is not None else None) for k in ms[0]}
                acc[split]["dec"].setdefault(v, []).append((len(idx), [[rows[i] for i in idx], [[1 / (1 + np.exp(-(z[i] + c))) for i in idx] for z, c in lst]]))
        out["collections"][beir] = {"name": d["name"], **res}
        h = res["heldout"]
        print(f"{d['name']:14s} nDCG@10 bm25 {h['bm25']['ndcg10']:.3f} rr {h['reranker']['ndcg10']:.3f}  MRR {h['reranker']['mrr10']:.3f}  "
              f"R@30 {h['recall30']:.3f} | v1 F1 {h['refit_v1']['f1']:.3f} ECE {h['refit_v1']['ece']:.3f} "
              f"ansAUC {h['refit_v1']['answerability_auc']} AURC {h['refit_v1']['aurc']:.3f}", file=sys.stderr, flush=True)
    for split, a in acc.items():
        rk = np.concatenate(a["rank"])
        pooled = {"queries": len(rk), "bm25": {"ndcg10": float(rk[:, 0].mean()), "mrr10": float(rk[:, 1].mean())},
                  "reranker": {"ndcg10": float(rk[:, 2].mean()), "mrr10": float(rk[:, 3].mean())}, "recall30": float(rk[:, 4].mean())}
        for v, parts in a["dec"].items():
            seeds = len(parts[0][1][1])
            per = []
            for s in range(seeds):
                rows = [r for _, (rs, _) in parts for r in rs]
                ps = [p for _, (_, pl) in parts for p in pl[s]]
                per.append(decision_metrics(rows, ps))
            pooled[v] = {k: (float(np.mean([x[k] for x in per])) if per[0][k] is not None else None) for k in per[0]}
        out["pooled"][split] = pooled
    h = out["pooled"]["heldout"]
    print(json.dumps(h, indent=1), file=sys.stderr)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
