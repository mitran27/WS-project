"""DecisionRanker in a customer-support answer engine: the paper's application (Section 5.8, Appendix E).

A support search box sits in front of a help centre and, for each question, must decide (i) whether any article
answers it or the question goes to a person, (ii) how many articles to show and hand to an answer writer, and
(iii) how confident each one is. DecisionRanker's outputs map onto these decisions one to one:

  return_count k = 0            hand the question to the support team (abstain)
  return_count k = 1            show that article as the answer
  return_count k >= 2           answer from the top-k articles, in the reranker's order
  answerability, expected_count, p_relevant and the expected-F1 curve are shown to the agent and logged.

The help centre is fictional (`helpcentre.json`: 56 articles, 14 labelled calibration queries, 10 labelled held-out
queries, all written for this demo). Every number on the page is a real output of the released model
(checkpoints/decisionranker, v1) on CPU; the paper's screenshots are of the live page (python main.py serve). The head and the ranking are unchanged. Only the offset is refitted with
DecisionRanker.recalibrate on the calibration queries, which is the step the paper says a new domain needs. The
held-out queries are scored with the TREC DL offset and with the recalibrated one.

    PYTHONPATH=inference:training:baseline python -m decisionranker.app.answer_engine            # scores (cached) and outputs.json
    python main.py serve                                                  # the same engine on a local web page
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from decisionranker.model import KMAX, DecisionRanker, expected_f1_curve, report_order

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "helpcentre.json"
CACHE = Path("work/answer_engine/scores.npz")
OUT = Path("results/answer_engine")
FIG = Path("paper/figs")


def load() -> dict:
    return json.loads(CORPUS.read_text())


def score_all(m: DecisionRanker, kb: dict) -> dict:
    """Frozen reranker on every (query, article) pair; cached by the corpus hash."""
    queries = [x["q"] for x in kb["calibration"] + kb["heldout"]]
    texts = [f'{a["title"]}. {a["text"]}' for a in kb["articles"]]
    digest = hashlib.sha256(json.dumps([texts, queries]).encode()).hexdigest()[:16]   # labels may change freely
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        if str(z["digest"]) == digest:
            return {q: (z["H"][i], z["R"][i]) for i, q in enumerate(queries)}
    H, R = [], []
    for i, q in enumerate(queries):
        h, r = m.score(q, texts)
        H.append(h), R.append(r)
        print(f"  scored {i + 1}/{len(queries)}: {q}", file=sys.stderr)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, H=np.stack(H), R=np.stack(R), digest=digest)
    return {q: (H[i], R[i]) for i, q in enumerate(queries)}


def labels(kb: dict, rel: list) -> np.ndarray:
    return np.array([1 if a["id"] in rel else 0 for a in kb["articles"]])


def full(m: DecisionRanker, kb: dict, H, R, offset: float, texts: list | None = None, diversify: bool = False) -> dict:
    """decide() plus the expected-F1 curve, under a given offset (texts: for the near-duplicate flags and diversify)."""
    keep = m.offset
    m.offset = offset
    ids = [a["id"] for a in kb["articles"]]
    out = m.decide(H, R, ids, texts=texts, diversify=diversify)
    p = torch.sigmoid(m.logits(H, R)).double().numpy()
    m.offset = keep
    order = report_order(np.asarray(R, np.float32), np.array(ids))
    out["f1_curve"] = [float(v) for v in expected_f1_curve(p[order], max_k=KMAX)]
    return out


def score_decision(out: dict, rel: list) -> dict:
    """Returned-set F1 against the labels (an abstention on an empty question scores 1)."""
    ret, rel = set(out["returned"]), set(rel)
    if not ret and not rel:
        f1 = 1.0
    elif not ret or not rel:
        f1 = 0.0
    else:
        tp = len(ret & rel)
        f1 = 2 * tp / (len(ret) + len(rel))
    return {"f1": f1, "abstain_ok": (len(ret) == 0) == (len(rel) == 0),
            "count_err": abs(out["expected_count"] - len(rel))}


def run(write: bool = True) -> dict:
    torch.set_num_threads(8)
    kb = load()
    m = DecisionRanker.load()
    scores = score_all(m, kb)
    trec = m.offset
    pools = [(*scores[x["q"]], labels(kb, x["relevant"])) for x in kb["calibration"]]
    new = m.recalibrate(pools, "Quillfoot help centre (14 labelled queries)")
    m.offset = trec
    titles = {a["id"]: a["title"] for a in kb["articles"]}
    texts = {a["id"]: a["text"] for a in kb["articles"]}
    rows, summary = [], {}
    for name, off in (("trec_dl", trec), ("help_centre", new)):
        res = []
        for x in kb["heldout"]:
            o = full(m, kb, *scores[x["q"]], off)
            res.append({"q": x["q"], "relevant": x["relevant"],
                        "answerability": o["answerability"], "expected_count": o["expected_count"],
                        "return_count": o["return_count"], "expected_f1": o["expected_f1"], "f1_curve": o["f1_curve"],
                        "returned": o["returned"], "ranking": o["ranking"][:8], **score_decision(o, x["relevant"])})
        n_ans = sum(1 for r in res if r["relevant"])
        summary[name] = {
            "offset": off,
            "mean_f1": float(np.mean([r["f1"] for r in res])),
            "answered_correctly": sum(1 for r in res if r["relevant"] and r["return_count"] > 0),
            "answerable": n_ans,
            "abstained_correctly": sum(1 for r in res if not r["relevant"] and r["return_count"] == 0),
            "unanswerable": len(res) - n_ans,
            "count_mae": float(np.mean([r["count_err"] for r in res])),
        }
        rows.append((name, res))
    out = {"model": m.stamp, "corpus": kb["name"], "articles": len(kb["articles"]),
           "calibration_queries": len(kb["calibration"]), "summary": summary,
           "heldout": {name: res for name, res in rows}, "titles": titles, "texts": texts}
    if write:                                         # the check in inference/run.py compares without rewriting
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "outputs.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> None:
    out = run()
    for name, s in out["summary"].items():
        print(f"{name:12s} offset {s['offset']:+.3f}  mean F1 {s['mean_f1']:.3f}  answered {s['answered_correctly']}/"
              f"{s['answerable']}  abstained {s['abstained_correctly']}/{s['unanswerable']}  count MAE {s['count_mae']:.2f}")
    for name, res in out["heldout"].items():
        print(f"\n== {name}")
        for r in res:
            print(f"  k={r['return_count']:2d} ans={r['answerability']:.3f} E[n]={r['expected_count']:5.2f} "
                  f"F1={r['f1']:.2f} | {r['q']} | top: " +
                  ", ".join(f"{x['id']} {x['p_relevant']:.2f}" for x in r["ranking"][:4]))


if __name__ == "__main__":
    main()
